import torch

from clip_encoder_gan.morph.decoder import ContextDecoder, ImageDecoder
from clip_encoder_gan.morph.diffusion import DiffusionScheduler, SimpleUNet
from clip_encoder_gan.morph.gan import Discriminator, Generator
from clip_encoder_gan.morph.vae import TinyVAE, vae_loss
from clip_encoder_gan.morph.vq_ldm import Decoder, Encoder, LatentUNetCond, VectorQuantizer


def test_image_decoder_shape():
    out = ImageDecoder()(torch.randn(2, 512))
    assert out.shape == (2, 3, 64, 64)
    assert out.min() >= -1.0 - 1e-5 and out.max() <= 1.0 + 1e-5


def test_context_decoder_shape():
    out = ContextDecoder()(torch.randn(2, 512))
    assert out.shape == (2, 3, 96, 96)


def test_gan_shapes():
    gen = Generator()(torch.randn(2, 512))
    assert gen.shape == (2, 3, 96, 96)
    logits = Discriminator()(gen)
    assert logits.shape == (2, 1)


def test_unet_and_scheduler():
    sched = DiffusionScheduler(timesteps=10, device="cpu")
    x = torch.randn(2, 3, 64, 64)
    t = sched.sample_timesteps(2)
    noisy, noise = sched.noise_images(x, t)
    assert noisy.shape == x.shape
    pred = SimpleUNet()(noisy, t, torch.randn(2, 512))
    assert pred.shape == noise.shape
    assert int(t.min()) >= 0
    assert int(t.max()) < 10


def test_vae_forward():
    vae = TinyVAE(latent=32, base=8)
    x = torch.randn(2, 3, 256, 256)
    recon, mean, logvar, kl = vae(x)
    assert recon.shape == x.shape
    assert mean.shape[1] == 32
    loss, recon_l, kl_l = vae_loss(recon, x, kl)
    assert torch.isfinite(loss)


def test_vq_roundtrip_shapes():
    enc = Encoder(base=16, zdim=32)
    vq = VectorQuantizer(num_codes=16, code_dim=32)
    dec = Decoder(base=16, zdim=32)
    x = torch.randn(1, 3, 128, 128)
    z = enc(x)
    quant, loss, idx = vq(z)
    recon = dec(quant)
    assert recon.shape == x.shape
    assert torch.isfinite(loss)
    unet = LatentUNetCond(in_ch=32, base=16)
    pred = unet(quant, torch.randn(1, 512))
    assert pred.shape == quant.shape
