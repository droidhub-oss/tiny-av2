# Tiny AV2, GPU upscale

A browser test: decode a small AV2 stream in WebAssembly, enlarge it to 720p
with a small neural network in WebGPU, and compare it with the original.

Needs a browser with WebGPU and WebCodecs. Chrome is the fastest.
See [CREDITS.md](CREDITS.md) for the clips and the decoder.
