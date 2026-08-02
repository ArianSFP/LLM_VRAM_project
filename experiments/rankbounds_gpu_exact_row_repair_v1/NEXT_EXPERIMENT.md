# Next experiment

The single most fruitful next experiment is a lossless GPU residual-streaming
baseline, not a larger interval-sealing trace. Implement a fused backend-native
kernel that dynamically quantizes the activation exactly as the pinned Q8xQ8
backend does, decodes the complete six residual bits on device, and measures
lossless entropy/bit-plane compression plus 4-KiB and 64-KiB page traffic.

The reason is now empirical: both authenticated smoke layers have `f=1.0`
through D6 at every block width and norm encoding, and the complete layer-39
exact-block audit needs all residual blocks even under an oracle ordering.
Capturing more tokens cannot make this operating point economical unless a new
mechanism reduces the bytes needed to obtain the exact final dot.

The next run should therefore answer whether the unavoidable complete residual
can itself be streamed below six physical bits per coefficient through a
lossless codec while preserving the dynamic-Q8 activation quantizer, Q8xQ8
integer/block accumulation, routed order, and float32 add order. It should use
the current 18.1-MB authenticated L38/L39 package first, then expand only if
measured physical traffic is below the current 6,291,520-byte layer baseline.

Do not open held-out data, train codebooks, or capture all 40 layers for the
current sealing method: the specified stop rules have fired.
