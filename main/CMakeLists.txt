idf_component_register(SRCS "main.cpp"
                       INCLUDE_DIRS 
                       "."
                       "tensor/"
                       "llama2/"
                       PRIV_REQUIRES fmt
                                     esp_wifi
                                     esp_netif
                                     esp_event
                                     nvs_flash
                                     lwip
                                     esp_timer
                                     esp_partition
                                     spi_flash
                       EMBED_FILES "../models/tokenizer.bin")
