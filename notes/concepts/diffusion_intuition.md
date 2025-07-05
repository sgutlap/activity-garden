# Diffusion Model Intuition (Student Version)

## Core Idea
- Forward process: gradually add noise.
- Reverse process: train a model to remove noise step by step.

## Why This Is Cool
Instead of generating image pixels all at once, it learns a denoising trajectory.

## My Intuition
If model can predict noise accurately across timesteps, it can walk backward from random noise to structured sample.

## Things I Still Need To Improve
- Better understanding of U-Net architecture details.
- Better intuition for scheduler choices and sample quality tradeoffs.
