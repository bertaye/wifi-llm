#pragma once

#include <cstring>
#include <fmt/core.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"

// Station-mode WiFi. Join() blocks until an IP is obtained or maxRetries
// consecutive connect failures. The instance owns the event handlers and
// keeps auto-reconnecting after a successful join, so it must outlive the
// connection (make it long-lived, e.g. local to app_main)
class WifiManager
{
public:
    // Join a 2.4 GHz network. True once an IP is assigned, false after
    // maxRetries consecutive failures (bad password, AP out of range, ...)
    bool Join(const char* ssid, const char* password, int maxRetries = 5)
    {
        this->maxRetries = maxRetries;

        esp_err_t err = nvs_flash_init();
        if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
            ESP_ERROR_CHECK(nvs_flash_erase());
            ESP_ERROR_CHECK(nvs_flash_init());
        }
        ESP_ERROR_CHECK(esp_netif_init());
        ESP_ERROR_CHECK(esp_event_loop_create_default());
        esp_netif_create_default_wifi_sta();

        wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
        ESP_ERROR_CHECK(esp_wifi_init(&init));

        events = xEventGroupCreate();
        ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, OnEvent, this));
        ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, OnEvent, this));

        wifi_config_t cfg = {};
        strlcpy((char*)cfg.sta.ssid, ssid, sizeof(cfg.sta.ssid));
        strlcpy((char*)cfg.sta.password, password, sizeof(cfg.sta.password));
        ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
        ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &cfg));
        ESP_ERROR_CHECK(esp_wifi_start());
        esp_wifi_set_ps(WIFI_PS_NONE);  // modem sleep adds ~100ms+ latency per round trip

        fmt::print("wifi: joining '{}'...\n", ssid);
        EventBits_t bits = xEventGroupWaitBits(events, ConnectedBit | FailedBit,
                                               pdTRUE, pdFALSE, portMAX_DELAY);
        return bits & ConnectedBit;
    }

    esp_ip4_addr_t Ip() const { return ip; }

private:
    static void OnEvent(void* arg, esp_event_base_t base, int32_t id, void* data)
    {
        auto* self = static_cast<WifiManager*>(arg);
        if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
            esp_wifi_connect();
        } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
            if (self->retries++ < self->maxRetries) {
                fmt::print("wifi: disconnected, retry {}/{}\n", self->retries, self->maxRetries);
                esp_wifi_connect();
            } else {
                xEventGroupSetBits(self->events, FailedBit);
            }
        } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
            self->ip = static_cast<ip_event_got_ip_t*>(data)->ip_info.ip;
            self->retries = 0;
            xEventGroupSetBits(self->events, ConnectedBit);
        }
    }

    static constexpr EventBits_t ConnectedBit = BIT0;
    static constexpr EventBits_t FailedBit    = BIT1;

    EventGroupHandle_t events = nullptr;
    esp_ip4_addr_t ip{};
    int retries = 0;
    int maxRetries = 0;
};
