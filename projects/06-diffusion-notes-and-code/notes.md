# Diffusion Scratch Notes

I kept this intentionally simple:
- data is 2D points, not images
- denoiser is a tiny MLP
- objective is basic MSE on noise prediction

## What I learned
- timestep embedding matters even in tiny setup
- noise schedule strongly impacts sample quality
- if training loss improves but samples stay bad, sampling loop can still be wrong
