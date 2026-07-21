/* ESP32 streaming inference: the ESP32 listens; ModelHost (PC) connects,
 * greets with the model config, then serves weight slices on demand while
 * StreamingModel generates greedily. tokenizer.bin rides along in the app
 * image, so tokens decode to text on-device, straight from memory-mapped
 * flash. Radio: home WiFi per wifi_config.h. */
#include <fmt/core.h>
#include <cstdint>
#include "sdkconfig.h"
#include <string>
#include <vector>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "lwip/sockets.h"

#include "Esp32MemoryManager.h"
#include "WifiManager.h"
#include "wifi_config.h"
#include "MMapTokenizer.h"
#include "StreamingModel.h"
#include "StreamingTensor.h"

/* RAM knobs. The buffer holds weight chunks (anything >= one row works; larger
 * just means fewer, bigger bites). With the KV cache every step is single
 * token, so peak heap no longer grows with the story and generation just
 * runs until EOS. Per target: the classic ESP32 (WROOM) has far less free
 * DRAM once WiFi is up, so it gets a smaller buffer than the S3. */
#if defined(CONFIG_IDF_TARGET_ESP32S3)
static constexpr size_t BUFFER_BYTES = 96 * 1024;
#elif defined(CONFIG_IDF_TARGET_ESP32)
static constexpr size_t BUFFER_BYTES = 48 * 1024;
#else
static constexpr size_t BUFFER_BYTES = 48 * 1024;
#endif
static constexpr float TEMPERATURE = 1.0f; // <= 0 for greedy (deterministic)
static constexpr uint8_t WINDOW = 10;

static void print_heap(const char *when)
{
    fmt::print("heap [{}]: free {} KiB, largest block {} KiB\n", when,
               heap_caps_get_free_size(MALLOC_CAP_8BIT) / 1024,
               heap_caps_get_largest_free_block(MALLOC_CAP_8BIT) / 1024);
}

static int tcp_listen(uint16_t port)
{
    int s = socket(AF_INET, SOCK_STREAM, 0);
    assert(s >= 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);
    ESP_ERROR_CHECK(bind(s, (sockaddr *)&addr, sizeof(addr)) == 0 ? ESP_OK : ESP_FAIL);
    listen(s, 1);
    return s;
}

/* One connected ModelHost: build the model from its greeting, generate
 * greedily from BOS, print each decoded token with its metrics
 */
static void run_generation(int conn)
{
    int one = 1;
    setsockopt(conn, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    StreamingModel model(conn, BUFFER_BYTES, WINDOW);
    const auto &c = model.Config();
    fmt::print("config: dim={} hidden={} layers={} heads={} kv_heads={} vocab={} seq={}\n",
               c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, c.seq_len);
    print_heap("model ready");

    const auto tokenizerBlob = Esp32MemoryManager::EmbeddedTokenizer();
    const MMapTokenizer tokenizer(tokenizerBlob.data, tokenizerBlob.data + tokenizerBlob.size);

    /* The KV cache makes each step single-token: feed the previous token,
     * get the next. The model slides its own window (BOS pinned). */
    int token = MMapTokenizer::BosToken;
    std::string text;
    const int64_t t0 = esp_timer_get_time();
    for (;;)
    {
        StreamingTensorBase::DownloadMicros = 0;
        StreamingTensorBase::DownloadBytes = 0;
        StreamingTensorBase::DownloadCount = 0;
        model.matmulMicros = 0;
        const int64_t st0 = esp_timer_get_time();
        const int next = model.ForwardWithKVCache(token, TEMPERATURE);
        const double secs = (esp_timer_get_time() - st0) / 1e6;
        const double netSecs = StreamingTensorBase::DownloadMicros / 1e6;
        const double matmulSecs = model.matmulMicros / 1e6;
        if (next == MMapTokenizer::EosToken)
        {
            fmt::print("[eos]\n");
            break;
        }
        const std::string piece = tokenizer.Decode(token, next);
        token = next;
        text += piece;
        fmt::print("token {:6} '\x1b[33m{}\x1b[0m'  ({:.2f} s, free heap {} KiB, worst-ever heap {} KiB)\n",
                   next, piece, secs, Esp32MemoryManager::FreeHeap() / 1024,
                   Esp32MemoryManager::WorstEverFreeHeap() / 1024);
        fmt::print("        net {:.2f} s ({} reqs, {:.1f} ms/req, {:.0f} KB/s) matmul {:.2f} s other {:.2f} s\n",
                   netSecs, StreamingTensorBase::DownloadCount,
                   1e3 * netSecs / StreamingTensorBase::DownloadCount,
                   StreamingTensorBase::DownloadBytes / 1024.0 / netSecs,
                   matmulSecs, secs - netSecs - matmulSecs);
        fmt::print("=======\n{}\n=======\n", text);
    }
    const double total = (esp_timer_get_time() - t0) / 1e6;
}

static void serve_task(void *)
{
    int listener = tcp_listen(LISTEN_PORT);
    fmt::print("listening on port {} ; run ./ModelHost <this-ip> per generation\n", LISTEN_PORT);

    while (true)
    {
        sockaddr_in peer = {};
        socklen_t peerLen = sizeof(peer);
        const int conn = accept(listener, (sockaddr *)&peer, &peerLen);
        if (conn < 0)
        {
            continue;
        }
        fmt::print("ModelHost connected: {}\n", inet_ntoa(peer.sin_addr));
        run_generation(conn);
        close(conn);
        print_heap("generation done");
        fmt::print("waiting for next ModelHost\n");
    }
}

extern "C" void app_main(void)
{
    Esp32MemoryManager::PrintLayout();

    static WifiManager wifi;
    while (!wifi.Join(WIFI_SSID, WIFI_PASS))
    {
        fmt::print("wifi join failed, rebooting\n");
        vTaskDelay(pdMS_TO_TICKS(5000));
        esp_restart();
    }
    esp_ip4_addr_t ip = wifi.Ip();
    fmt::print("ip: {}.{}.{}.{}\n", IP2STR(&ip));
    print_heap("wifi up");

    /* Inference runs deep call chains through the tensor ops and fmt;
     * app_main's 3.5 KiB stack is not enough, so serving gets its own task. */
    xTaskCreate(serve_task, "llm", 16384, nullptr, 5, nullptr);
}
