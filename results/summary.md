## val split (official 500 images, 1024x512 protocol)

| run | TTA | mIoU | pixel acc | mean acc |
|---|---|---|---|---|
| b0scratch | none | 0.6577 | 0.9393 | 0.7432 |
| b0scratch | ms | 0.6618 | 0.9410 | 0.7414 |
| b0scratch | flip | 0.6621 | 0.9401 | 0.7458 |
| b0scratch | full | 0.6654 | 0.9415 | 0.7439 |
| official_b0 | none | 0.6902 | 0.9435 | 0.7801 |
| b0ft | none | 0.7018 | 0.9473 | 0.7871 |
| b0ft | flip | 0.7039 | 0.9481 | 0.7881 |
| b0ft | full | 0.7073 | 0.9494 | 0.7874 |
| official_b2 | none | 0.7308 | 0.9501 | 0.8158 |
| b2ft | none | 0.7521 | 0.9565 | 0.8329 |
| b2ft | flip | 0.7567 | 0.9571 | 0.8361 |
| b2ft | full | 0.7630 | 0.9585 | 0.8383 |

## latency (batch=1, 1024x512, RTX 3060 Laptop)

| model | precision | p50 ms | p95 ms | img/s |
|---|---|---|---|---|
| b0ft | fp32 | 22.3 | 25.4 | 44.9 |
| b0ft | fp16 | 18.4 | 29.8 | 54.2 |
| b0scratch | fp32 | 22.1 | 23.6 | 45.3 |
| b0scratch | fp16 | 20.2 | 29.2 | 49.5 |
| b2ft | fp32 | 78.5 | 79.1 | 12.7 |
| b2ft | fp16 | 56.0 | 65.8 | 17.8 |
