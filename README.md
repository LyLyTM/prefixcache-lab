# prefixcache-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **một burst ngắn đẩy trạng thái hội thoại khỏi prefix
cache thì vì sao hệ thống kẹt chậm rất lâu sau khi burst đã hết, và cách
nào thoát được?**

Lấy cảm hứng từ abstract của *Short Prompts, Still Trapped: A Metastable
Prefix-Cache Failure in vLLM* (Kalmamatov, Tolubaeva, arXiv:2612.37815,
nộp 22/12/2026, sửa 24/12/2026). Lab này chỉ đọc abstract, **không tái
lập** thí nghiệm Qwen3-4B/vLLM/RTX 3090 hay số liệu gốc (burst 3 phút làm
backlog tăng suốt 75 phút quan sát ở 4/4 lịch, TTFT trung vị 0,1 giây lên
~3 phút, giảm tải một nửa hết backlog sau 40–50 phút, closed-loop kẹt 5/5
còn open-loop 0/5 — khẳng định của tác giả). Mọi số dưới đây là của mô
hình tự hình thức hoá trong repo này.

## Mô hình

- Hàng đợi rời rạc theo bước: backlog `b`, cache còn/mất. Tốc độ phục vụ
  `mu_hit = 16` khi còn cache, `mu_miss = 9` khi mất. Cache bị đẩy ra khi
  `b > K = 6` (burst request lạ chiếm chỗ), chỉ hồi khi backlog rút về 0
  (hoặc mức `regain` tuỳ chọn).
- Tải chuẩn: arrivals `Binomial(20, 1/2)` mỗi bước, trung bình 10 =
  **1,11 × mu_miss** (theo tỉ lệ 1,11 trong abstract), chân trời 75 bước,
  burst = +12 arrivals lạ/bước trong 3 bước.
- Open-loop: arrivals độc lập. Closed-loop: `N` agent, chỉ agent đang rảnh
  mới gửi lượt tiếp theo — arrivals `Binomial(N-b, p)`, tải tự hãm khi
  backlog tăng.
- DP phân phối exact bằng trọng số nguyên trên mẫu số chung (không phình
  gcd của `Fraction` từng bước); backlog cắt ở cap và khối lượng tại cap
  được báo cáo, không cắt lặng. Thời gian chạm kỳ vọng (mất cache / hồi
  cache) giải exact bằng hệ tuyến tính, có ghi rõ cap cắt trạng thái.
- Thêm: mô hình fluid xác định (hysteresis dạng đóng), working-set LRU
  tuần hoàn, giả thuyết overlap cho khoảng cách open/closed-loop, và
  fluid hai lớp (ưu tiên session quay lại).

## Phát hiện chính (exact)

- **Vùng bẫy là khoảng mở `mu_miss < lam < mu_hit`, và biên dưới là sắc**:
  fluid `lam = 10` không burst thì khoẻ mãi (`b = 0`), burst +12×3 thì mất
  cache ở bước 1 và backlog tăng đúng `lam - mu_miss = 1`/bước vô hạn
  (`b75 = 97`). `lam = 8 < mu_miss` cũng mất cache vì burst nhưng tự rút
  về 0; `lam = 9 = mu_miss` là biên marginal: backlog đứng yên ở 22,
  không tăng cũng **không bao giờ rút**. Burst tối thiểu để đẩy cache ra
  (fluid, 3 bước) là extra > 8/bước.
- **Ngẫu nhiên làm ngưỡng thành vách xác suất**: không burst, `P(mất
  cache)` ở bước 75 gần như 0 ở mọi tải 8–12. Có burst +12×3:
  `P_lost = 0,0018` ở tải 8 (0,89×mu_miss), **0,7544 ở tải 9
  (đúng 1,00×)**, 0,9983 ở tải 10 (1,11×), ~1 ở tải ≥ 11. Chỉ cần tải
  chạm mức phục vụ không-cache là burst ngắn đã đủ bẫy phần lớn lịch.
- **Burst không cần dài, cần đủ tổng lượng vượt**: +8/bước thì 1 bước
  `P_lost = 0,0200`, 2 bước 0,2134, 3 bước 0,4727, 5 bước 0,8122.
  Ngược lại cache lớn hơn (K lớn) chỉ cứu khi K vượt tổng lượng burst
  dồn: K = 6 → 0,9983, K = 12 → 0,9222, K = 20 → 0,2596, K = 40 → ~0.
  Tăng gấp đôi cache gần như không ăn thua; tăng gấp ~6 lần mới thoát.
- **Closed-loop tự hãm backlog nhưng không tự cứu cache**: N = 24,
  p = 1/2, cùng burst: `E[b] = 2,74` so open-loop 99,5 và phục vụ nhiều
  hơn (746 so 686 request/75 bước), nhưng `P_lost` vẫn 0,4408 — agent
  chờ nhau nên hàng đợi bị chặn ở N, song cache vẫn mất và không hồi vì
  backlog hiếm khi về đúng 0. N càng lớn (tải chào càng cao) càng dễ
  kẹt: N = 40 cho `P_lost = 0,8274`. Lưu ý mô hình này cho closed-loop
  *nhẹ hơn* open-loop, ngược dấu quan sát trong abstract — xem giả thuyết
  overlap bên dưới.
- **Thoát bẫy: giảm tải và admission control thắng, prewarm chỉ thắng
  khi chạm được mức hồi**: từ trạng thái kẹt `b = 30`, không làm gì thì
  `P_lost@75 = 1`, `E[b] = 105`. Giảm tải một nửa ngay: hồi chắc chắn,
  nhưng chỉ phục vụ 405 request (chờ tới t = 25 mới giảm: 530).
  Admission cap 12 (> K) hồi với `P_lost = 0,0015` mà vẫn phục vụ 721,5
  request, từ chối 85,5 — chặn backlog hữu hạn biến hàng đợi phân kỳ
  thành random walk quay về 0 được. Cap 6 (= K) hồi chắc chắn nhưng từ
  chối 368. Prewarm hồi-cache-ở-`b<=20` gần như vô dụng (`P_lost =
  0,9871`, backlog đang tăng không bao giờ xuống tới 20), còn
  `regain<=35` (trên backlog hiện tại) phá bẫy ngay (`P_lost = 0,0125`,
  phục vụ 778,6 — nhiều nhất mọi chính sách, vì không shed tải nào).
- **Phòng ngừa rẻ hơn chữa, và admission cap lỏng đã đủ**: từ trạng thái
  khoẻ gặp burst, baseline `P_lost = 0,9983`, phục vụ 686,5. Ghim cache
  (pin) không bao giờ mất, phục vụ 786. Admission cap 12: `P_lost ≈ 0`,
  phục vụ 740,3, từ chối 45,7 — gần bằng shed toàn bộ burst (750) mà
  không cần biết trước burst là gì. Cap 6 cũng an toàn tuyệt đối nhưng
  phục vụ chỉ 448.
- **Thời gian chạm: mất cache hiếm tới mức phi thực, hồi cache thì
  không**: kỳ vọng số bước tới lần mất cache đầu tiên từ trạng thái khoẻ
  là ~1,35×10^14 ở tải 8, ~1,44×10^12 ở tải 9, ~2,37×10^10 ở tải 10
  (cap trạng thái 40) — không burst thì gần như không bao giờ tự mất.
  Nhưng kỳ vọng hồi cache từ `b = 30` là 31,0 bước ở tải 8, 333 ở tải 9,
  và 5,78×10^7 ở tải 10; tăng cap 32 → 40 → 48 làm số này phình
  2,3×10^6 → 5,8×10^7 → 1,4×10^9 ở tải 10 trong khi ở tải 8 đứng yên
  (30,4 → 31,0 → 31,0): đúng dấu hiệu bẫy là hấp thụ khi không cắt cap.
- **Cơ chế vi mô là vách working-set**: LRU tuần hoàn với W prefix phân
  biệt và S = 8 slot: W ≤ 8 hit 100% sau warmup, W = 9 hit **0% mãi
  mãi**. Hit rate rơi từ 1 xuống 0 kéo `mu` hiệu dụng 16 → 9; chỉ cần
  hit rate dưới ~0,22 là `mu` hiệu dụng tụt dưới tải 10 và bẫy đóng.
- **Giả thuyết overlap cho open-loop thoát còn closed-loop kẹt** (abstract
  nói chưa rõ nguyên nhân): nếu một phần lượt gửi chồng lên lượt trước
  dùng chung prefix đã tính lại, tiết kiệm một nửa chi phí miss trên các
  lượt đó, thì `mu_miss` hiệu dụng vượt tải 10 khi tỉ lệ overlap > 1/5.
  Dưới ngưỡng đó vẫn kẹt. Đây là giả thuyết mô hình hoá để kiểm chứng,
  không phải kết luận về hệ thật.
- **Ưu tiên session quay lại bảo vệ được lớp đó, không chữa được bẫy**:
  fluid hai lớp (returning 7, new 3, burst trên lớp new): FIFO cho diện
  tích backlog returning 3.082; ưu tiên returning đưa diện tích đó về
  **0** (7 < mu_miss = 9 nên lớp returning không bao giờ chờ) nhưng tổng
  backlog vẫn 97 và cache vẫn mất — toàn bộ đau đớn dồn sang lớp new
  (diện tích 4.471). Ưu tiên là công cụ phân phối thiệt hại, không phải
  thuốc chữa metastable.

## Chạy

```bash
python3 -m unittest discover -s tests   # 27 test
python3 benchmarks/run_benchmarks.py    # 10 bảng, ~18 giây
```

## English summary

Exact (Fraction, no Monte Carlo) toy models of a metastable prefix-cache
failure, inspired by the abstract of arXiv:2612.37815 (not a reproduction
of its vLLM experiments). A discrete-time queue serves at mu_hit=16 with
its prefix cache and mu_miss=9 without; a burst that pushes the backlog
past K=6 evicts the cache, which only returns when the backlog drains to
zero. At load 10 (=1.11x mu_miss) the system is healthy forever without a
burst but a 3-step burst traps it with probability 0.9983; the trap
threshold is sharp at load = mu_miss (P_lost 0.0018 at 0.89x, 0.7544 at
1.00x). Closed-loop agents self-throttle the backlog yet still lose the
cache with probability 0.44. Halving the load and admission control
recover; prewarming only works if the regain level is actually reached.
Expected time to first eviction from healthy is ~10^10 steps, while
expected regain time from trapped diverges with the state cap at load
above mu_miss — the signature of an absorbing trap.
