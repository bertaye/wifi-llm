#pragma once

/* 2.4 GHz home WiFi (ESP32 has no 5 GHz support). */
#define WIFI_SSID static_assert(false, "Please set WIFI_SSID in wifi_config.h")
#define WIFI_PASS static_assert(false, "Please set WIFI_PASS in wifi_config.h")

#define LISTEN_PORT 9000
