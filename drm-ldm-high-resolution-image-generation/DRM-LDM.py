import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union, Dict
import os
import requests
from PIL import Image
from io import BytesIO
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
import logging
from diffusers import AutoencoderKL, UNet2DConditionModel, LMSDiscreteScheduler, DPMSolverMultistepScheduler, EulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer
from accelerate import Accelerator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ====================== Diffusion Core Functions ======================
def forward_diffusion(image, timesteps=1000):
    """
    Forward diffusion process that gradually adds noise to an image.
    
    Args:
        image: Input image tensor
        timesteps: Number of diffusion steps
        
    Returns:
        List of noisy images at each timestep
    """
    betas = np.linspace(0.0001, 0.02, timesteps)
    noisy_images = []
    current_image = image.copy()
    
    for t in range(timesteps):
        noise = np.random.normal(size=image.shape)
        current_image = np.sqrt(1 - betas[t]) * current_image + np.sqrt(betas[t]) * noise
        noisy_images.append(current_image)
    
    return noisy_images

def reverse_diffusion(noise, model, timesteps=1000):
    """
    Reverse diffusion process that gradually denoises an image using a trained model.
    
    Args:
        noise: Initial noise tensor
        model: Trained diffusion model
        timesteps: Number of diffusion steps
        
    Returns:
        Denoised image tensor
    """
    betas = np.linspace(0.0001, 0.02, timesteps)
    current_image = noise.copy()
    
    for t in reversed(range(timesteps)):
        predicted_noise = model.predict_noise(current_image, t)
        current_image = (current_image - betas[t] * predicted_noise) / np.sqrt(1 - betas[t])
    
    return current_image

# ====================== Model Components ======================
class TimeEmbedding(nn.Module):
    """Time step embedding module that converts timesteps to feature vectors."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.linear_1 = nn.Linear(dim, dim * 4)
        self.linear_2 = nn.Linear(dim * 4, dim)
        
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        
        embeddings = self.linear_1(embeddings)
        embeddings = F.silu(embeddings)
        embeddings = self.linear_2(embeddings)
        return embeddings

class CrossAttention(nn.Module):
    """Cross attention module for processing conditional information (like text features)."""
    def __init__(self, query_dim: int, context_dim: Optional[int] = None, heads: int = 8):
        super().__init__()
        inner_dim = query_dim
        context_dim = context_dim if context_dim is not None else query_dim
        
        self.heads = heads
        self.scale = (query_dim // heads) ** -0.5
        
        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)
        
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        context = context if context is not None else x
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        q = q.reshape(x.shape[0], -1, self.heads, q.shape[-1] // self.heads).permute(0, 2, 1, 3)
        k = k.reshape(context.shape[0], -1, self.heads, k.shape[-1] // self.heads).permute(0, 2, 1, 3)
        v = v.reshape(context.shape[0], -1, self.heads, v.shape[-1] // self.heads).permute(0, 2, 1, 3)
        
        attention = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        
        out = torch.matmul(attention, v)
        out = out.permute(0, 2, 1, 3).reshape(x.shape[0], -1, q.shape[-1] * self.heads)
        return self.to_out(out)

class ResnetBlock(nn.Module):
    """Residual block with time conditioning and optional cross attention."""
    def __init__(self, in_channels: int, out_channels: int, temb_channels: int, 
                 groups: int = 32, use_attention: bool = False):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        self.temb_proj = nn.Linear(temb_channels, out_channels)
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
            
        self.attn = CrossAttention(out_channels) if use_attention else None
            
    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = x
        h = self.norm1(h)
        h = F.silu(h)
        h = self.conv1(h)
        
        temb = self.temb_proj(F.silu(temb))[:, :, None, None]
        h = h + temb
        
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        
        if self.attn is not None:
            h = h.reshape(h.shape[0], h.shape[1], -1).transpose(1, 2)
            h = self.attn(h)
            h = h.transpose(1, 2).reshape(x.shape[0], -1, x.shape[2], x.shape[3])
        
        return h + self.shortcut(x)

class UNet2DConditionModel(nn.Module):
    """Conditional UNet model for diffusion models."""
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        model_channels: int = 320,
        time_embed_dim: int = 1280,
        context_dim: int = 768,
        attention_levels: Tuple[bool, ...] = (False, True, True, True),
    ):
        super().__init__()
        
        # Time embedding
        self.time_embed = TimeEmbedding(model_channels)
        self.time_embed_mlp = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
        
        # Input blocks
        self.input_blocks = nn.ModuleList([
            nn.Conv2d(in_channels, model_channels, kernel_size=3, padding=1)
        ])
        
        # Downsample blocks
        current_channels = model_channels
        channel_multipliers = [1, 2, 4, 4]
        for level, use_attention in enumerate(attention_levels):
            for _ in range(2):
                layers = [ResnetBlock(
                    current_channels,
                    current_channels * channel_multipliers[level],
                    time_embed_dim,
                    use_attention=use_attention
                )]
                current_channels = current_channels * channel_multipliers[level]
                self.input_blocks.append(nn.ModuleList(layers))
            
            if level != len(attention_levels) - 1:
                self.input_blocks.append(nn.Conv2d(
                    current_channels, current_channels,
                    kernel_size=3, stride=2, padding=1
                ))
        
        # Middle blocks
        self.middle_block = nn.ModuleList([
            ResnetBlock(current_channels, current_channels, time_embed_dim, use_attention=True),
            ResnetBlock(current_channels, current_channels, time_embed_dim, use_attention=False),
        ])
        
        # Upsample blocks
        self.output_blocks = nn.ModuleList([])
        for level, use_attention in enumerate(reversed(attention_levels)):
            for _ in range(3):
                layers = [ResnetBlock(
                    current_channels + self.input_blocks[-1].out_channels,
                    current_channels // 2,
                    time_embed_dim,
                    use_attention=use_attention
                )]
                current_channels = current_channels // 2
                self.output_blocks.append(nn.ModuleList(layers))
            
            if level != len(attention_levels) - 1:
                self.output_blocks.append(nn.Upsample(
                    scale_factor=2, mode='nearest'
                ))
        
        # Final output
        self.out = nn.Sequential(
            nn.GroupNorm(32, current_channels),
            nn.SiLU(),
            nn.Conv2d(current_channels, out_channels, kernel_size=3, padding=1),
        )
        
    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        temb = self.time_embed(timesteps)
        temb = self.time_embed_mlp(temb)
        
        h = x
        hs = []
        for module in self.input_blocks:
            if isinstance(module, nn.ModuleList):
                for layer in module:
                    h = layer(h, temb)
            else:
                h = module(h)
            hs.append(h)
        
        for module in self.middle_block:
            h = module(h, temb)
        
        for module in self.output_blocks:
            if isinstance(module, nn.ModuleList):
                h = torch.cat([h, hs.pop()], dim=1)
                for layer in module:
                    h = layer(h, temb)
            else:
                h = module(h)
        
        return self.out(h)

# ====================== Schedulers ======================
class PNDMScheduler:
    """PNDM (Pseudo Numerical Methods for Diffusion Models) scheduler."""
    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = "scaled_linear",
        skip_prk_steps: bool = True,
    ):
        self.num_train_timesteps = num_train_timesteps
        self.skip_prk_steps = skip_prk_steps
        
        if beta_schedule == "linear":
            self.betas = torch.linspace(beta_start, beta_end, num_train_timesteps)
        elif beta_schedule == "scaled_linear":
            self.betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2
        else:
            raise ValueError(f"Unknown beta schedule type: {beta_schedule}")
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        
        self.cur_model_output = None
        self.counter = 0
        self.prk_timesteps = None
        self.plms_timesteps = None
        self.timesteps = None
        self.init_noise_sigma = self.sqrt_one_minus_alphas_cumprod.max()
        
    def set_timesteps(self, num_inference_steps: int):
        step_ratio = self.num_train_timesteps // num_inference_steps
        timesteps = torch.arange(0, num_inference_steps) * step_ratio
        timesteps = timesteps.flip(0)
        
        if not self.skip_prk_steps:
            self.prk_timesteps = timesteps[:4]
            self.plms_timesteps = timesteps[4:]
        else:
            self.prk_timesteps = None
            self.plms_timesteps = timesteps
        
        self.timesteps = timesteps
        self.cur_model_output = None
        self.counter = 0
        
    def scale_model_input(self, sample: torch.Tensor, timestep: int) -> torch.Tensor:
        return sample
    
    def _get_prev_sample(self, sample: torch.Tensor, timestep: int, 
                        model_output: torch.Tensor) -> torch.Tensor:
        alpha = self.alphas[timestep]
        alpha_prev = self.alphas_cumprod[timestep-1] if timestep > 0 else torch.tensor(1.0)
        
        pred_sample = (sample - (1 - alpha).sqrt() * model_output) / alpha.sqrt()
        pred_sample_coef = alpha_prev.sqrt() * (1 - alpha) / (1 - alpha_prev)
        current_sample_coef = alpha.sqrt() * (1 - alpha_prev) / (1 - alpha_prev)
        
        prev_sample = pred_sample_coef * pred_sample + current_sample_coef * sample
        return prev_sample
    
    def step(self, model_output: torch.Tensor, timestep: int, 
            sample: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.counter < 3 or self.cur_model_output is None:
            self.cur_model_output = model_output
        
        if self.counter < 3:
            prev_sample = self._get_prev_sample(sample, timestep, model_output)
        else:
            model_outputs = [model_output]
            for i in range(3):
                model_outputs.append(self.cur_model_output[i])
            
            next_model_output = model_outputs[0] + (model_outputs[0] - model_outputs[1]) + \
                              (model_outputs[2] - model_outputs[3])
            prev_sample = self._get_prev_sample(sample, timestep, next_model_output)
        
        if self.counter < 3:
            self.cur_model_output = [model_output] if self.cur_model_output is None \
                else [model_output] + self.cur_model_output
        
        self.counter += 1
        return prev_sample, model_output

# ====================== Data Handling ======================
class ImageTextDataset(Dataset):
    """Custom image-text pair dataset."""
    def __init__(self, data_pairs, tokenizer, image_size=512):
        self.data_pairs = data_pairs
        self.tokenizer = tokenizer
        
        self.image_transforms = transforms.Compose([
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        
    def __len__(self):
        return len(self.data_pairs)
    
    def __getitem__(self, idx):
        item = self.data_pairs[idx]
        
        try:
            response = requests.get(item["image_url"])
            image = Image.open(BytesIO(response.content)).convert("RGB")
            image = self.image_transforms(image)
        except Exception as e:
            logger.error(f"Error loading image {item['image_url']}: {e}")
            image = torch.randn(3, 512, 512)
            
        text = item["text"]
        encoded_text = self.tokenizer(
            text,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            "image": image,
            "input_ids": encoded_text.input_ids[0],
            "attention_mask": encoded_text.attention_mask[0]
        }

# ====================== Training ======================
class LDMTrainer:
    """Trainer for Latent Diffusion Models."""
    def __init__(
        self,
        pretrained_model_name="CompVis/stable-diffusion-v1-4",
        device="cuda",
        train_batch_size=1,
        eval_batch_size=2,
        gradient_accumulation_steps=4,
        mixed_precision="fp16",
        learning_rate=1e-5,
        max_train_steps=50000,
        num_warmup_steps=100,
        save_steps=1000,
        eval_steps=500,
        output_dir="./ldm_model",
    ):
        self.pretrained_model_name = pretrained_model_name
        self.device = device
        self.train_batch_size = train_batch_size
        self.eval_batch_size = eval_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.mixed_precision = mixed_precision
        self.learning_rate = learning_rate
        self.max_train_steps = max_train_steps
        self.num_warmup_steps = num_warmup_steps
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        self.accelerator = Accelerator(
            gradient_accumulation_steps=gradient_accumulation_steps,
            mixed_precision=mixed_precision,
        )
        self._init_models()
        
    def _init_models(self):
        self.vae = AutoencoderKL.from_pretrained(
            self.pretrained_model_name,
            subfolder="vae"
        )
        self.vae.requires_grad_(False)
        
        self.tokenizer = CLIPTokenizer.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            "openai/clip-vit-large-patch14"
        )
        self.text_encoder.requires_grad_(False)
        
        self.unet = UNet2DConditionModel.from_pretrained(
            self.pretrained_model_name,
            subfolder="unet"
        )
    
    def prepare_data(self, train_pairs, val_pairs):
        train_dataset = ImageTextDataset(train_pairs, self.tokenizer)
        val_dataset = ImageTextDataset(val_pairs, self.tokenizer)
        
        self.train_dataloader = DataLoader(
            train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=4
        )
        
        self.val_dataloader = DataLoader(
            val_dataset,
            batch_size=self.eval_batch_size,
            shuffle=False,
            num_workers=4
        )
        
    def prepare_training(self):
        self.optimizer = torch.optim.AdamW(
            self.unet.parameters(),
            lr=self.learning_rate
        )
        
        self.lr_scheduler = get_scheduler(
            "cosine",
            optimizer=self.optimizer,
            num_warmup_steps=self.num_warmup_steps,
            num_training_steps=self.max_train_steps,
        )
        
        self.unet, self.optimizer, self.train_dataloader, self.val_dataloader, self.lr_scheduler = \
            self.accelerator.prepare(
                self.unet, self.optimizer, self.train_dataloader, 
                self.val_dataloader, self.lr_scheduler
            )
     
        self.vae = self.vae.to(self.accelerator.device)
        self.text_encoder = self.text_encoder.to(self.accelerator.device)

    def validate(self):
        self.unet.eval()
        val_loss = 0
        val_steps = 0
        
        for batch in self.val_dataloader:
            with torch.no_grad():
                latents = self.vae.encode(
                    batch["image"].to(dtype=self.vae.dtype)
                ).latent_dist.sample()
                latents = latents * 0.18215
                
                encoder_hidden_states = self.text_encoder(
                    batch["input_ids"].to(self.accelerator.device)
                )[0]
                
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],), device=latents.device
                )
                noisy_latents = self.noise_scheduler.add_noise(
                    latents, noise, timesteps
                )
                
                noise_pred = self.unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states
                ).sample
                
                loss = torch.nn.functional.mse_loss(
                    noise_pred.float(),
                    noise.float(),
                    reduction="mean"
                )
                
                val_loss += loss.detach().item()
                val_steps += 1
                
        avg_val_loss = val_loss / val_steps
        self.unet.train()
        return avg_val_loss

    def save_checkpoint(self, step, val_loss):
        if self.accelerator.is_main_process:
            checkpoint_dir = os.path.join(self.output_dir, f"checkpoint-{step}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            unwrapped_unet = self.accelerator.unwrap_model(self.unet)
            unwrapped_unet.save_pretrained(os.path.join(checkpoint_dir, "unet"))
            
            torch.save({
                "step": step,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "lr_scheduler_state_dict": self.lr_scheduler.state_dict(),
                "val_loss": val_loss
            }, os.path.join(checkpoint_dir, "optimizer_state.pt"))
            
            logger.info(f"Saved checkpoint at step {step} to {checkpoint_dir}")
        
    def train(self):
        progress_bar = tqdm(
            total=self.max_train_steps,
            disable=not self.accelerator.is_local_main_process
        )
        
        global_step = 0
        best_val_loss = float('inf')
        
        while global_step < self.max_train_steps:
            for batch in self.train_dataloader:
                with self.accelerator.accumulate(self.unet):
                    with torch.no_grad():
                        latents = self.vae.encode(
                            batch["image"].to(dtype=self.vae.dtype)
                        ).latent_dist.sample()
                        latents = latents * 0.18215
                    
                    with torch.no_grad():
                        encoder_hidden_states = self.text_encoder(
                            batch["input_ids"].to(self.accelerator.device)
                        )[0]
                    
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0, self.noise_scheduler.config.num_train_timesteps,
                        (latents.shape[0],), device=latents.device
                    )
                    noisy_latents = self.noise_scheduler.add_noise(
                        latents, noise, timesteps
                    )
                    
                    noise_pred = self.unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states
                    ).sample
                    
                    loss = torch.nn.functional.mse_loss(
                        noise_pred.float(),
                        noise.float(),
                        reduction="mean"
                    )
                    
                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(self.unet.parameters(), 1.0)
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                
                if self.accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    
                    if global_step % 100 == 0:
                        logs = {"loss": loss.detach().item(), "lr": self.lr_scheduler.get_last_lr()[0]}
                        progress_bar.set_postfix(**logs)
                  
                    if global_step % self.eval_steps == 0:
                        val_loss = self.validate()
                        logger.info(f"Step {global_step}: Validation Loss: {val_loss:.4f}")
                        
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            self.save_checkpoint(global_step, val_loss)
                    
                    elif global_step % self.save_steps == 0:
                        self.save_checkpoint(global_step, None)
                    
                    if global_step >= self.max_train_steps:
                        break
        
        if self.accelerator.is_main_process:
            self.unet = self.accelerator.unwrap_model(self.unet)
            self.save_model()
            
    def save_model(self, output_dir="./ldm_model"):
        os.makedirs(output_dir, exist_ok=True)
        self.unet.save_pretrained(os.path.join(output_dir, "unet"))
        logger.info(f"Model saved to {output_dir}")

# ====================== Inference ======================
class CustomLDMInference:
    """Custom Latent Diffusion Model inference class."""
    def __init__(
        self,
        checkpoint_dir: str,
        base_model_path: str = "runwayml/stable-diffusion-v1-5",
        scheduler_type: str = "dpm++",
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.float16,
    ):
        self.device = device
        self.torch_dtype = torch_dtype
        self._load_models(checkpoint_dir, base_model_path)
        self._setup_scheduler(scheduler_type)
        self._to_device()

    def _load_models(self, checkpoint_dir: str, base_model_path: str):
        try:
            self.vae = AutoencoderKL.from_pretrained(
                base_model_path,
                subfolder="vae",
                torch_dtype=self.torch_dtype
            )
            
            self.text_encoder = CLIPTextModel.from_pretrained(
                base_model_path,
                subfolder="text_encoder",
                torch_dtype=self.torch_dtype
            )
            
            self.tokenizer = CLIPTokenizer.from_pretrained(
                base_model_path,
                subfolder="tokenizer"
            )
            
            unet_path = os.path.join(checkpoint_dir, "unet")
            self.unet = UNet2DConditionModel.from_pretrained(
                unet_path,
                torch_dtype=self.torch_dtype
            )
            
            logger.info("Successfully loaded all model components")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            raise

    def _setup_scheduler(self, scheduler_type: str):
        config = {
            "num_train_timesteps": 1000,
            "beta_start": 0.00085,
            "beta_end": 0.012,
            "beta_schedule": "scaled_linear"
        }
        
        if scheduler_type == "dpm++":
            self.scheduler = DPMSolverMultistepScheduler.from_config(
                config,
                algorithm_type="dpmsolver++",
                solver_order=2
            )
        elif scheduler_type == "euler":
            self.scheduler = EulerDiscreteScheduler.from_config(config)
        elif scheduler_type == "lms":
            self.scheduler = LMSDiscreteScheduler.from_config(config)
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

    def _to_device(self):
        self.vae = self.vae.to(self.device)
        self.text_encoder = self.text_encoder.to(self.device)
        self.unet = self.unet.to(self.device)

    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Union[str, List[str]] = "",
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        num_images_per_prompt: int = 1,
        seed: Optional[int] = None,
        output_path: Optional[str] = None,
    ) -> List[Image.Image]:
        if seed is not None:
            torch.manual_seed(seed)
            
        if isinstance(prompt, str):
            prompt = [prompt]
        if isinstance(negative_prompt, str):
            negative_prompt = [negative_prompt]

        batch_size = len(prompt) * num_images_per_prompt

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        text_embeddings = self.text_encoder(
            text_inputs.input_ids.to(self.device)
        )[0]

        uncond_input = self.tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=text_inputs.input_ids.shape[-1],
            truncation=True,
            return_tensors="pt"
        )
        uncond_embeddings = self.text_encoder(
            uncond_input.input_ids.to(self.device)
        )[0]

        text_embeddings = text_embeddings.repeat(num_images_per_prompt, 1, 1)
        uncond_embeddings = uncond_embeddings.repeat(num_images_per_prompt, 1, 1)
        text_embeddings = torch.cat([uncond_embeddings, text_embeddings])

        latents = torch.randn(
            (batch_size, 4, height // 8, width // 8),
            device=self.device,
            dtype=self.torch_dtype
        )

        self.scheduler.set_timesteps(num_inference_steps)
        latents = latents * self.scheduler.init_noise_sigma

        for t in tqdm(self.scheduler.timesteps):
            latent_model_input = torch.cat([latents] * 2)
            
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            latents = self.scheduler.step(noise_pred, t, latents).prev_sample

        latents = 1 / 0.18215 * latents
        images = self.vae.decode(latents).sample
        images = (images / 2 + 0.5).clamp(0, 1)
        images = images.cpu().permute(0, 2, 3, 1).numpy()

        pil_images = []
        for image_array in images:
            image = Image.fromarray((image_array * 255).round().astype("uint8"))
            pil_images.append(image)

        if output_path:
            os.makedirs(output_path, exist_ok=True)
            for i, image in enumerate(pil_images):
                image.save(os.path.join(output_path, f"generated_{i}.png"))

        return pil_images

    def encode_prompt(self, prompt: str) -> torch.Tensor:
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        return self.text_encoder(text_inputs.input_ids.to(self.device))[0]

# ====================== Main Execution ======================
if __name__ == "__main__":
    # Example usage for training
    train_pairs = [
        {
            "image_url": "https://example.com/train_image1.jpg",
            "text": "一只可爱的猫咪在草地上玩耍"
        },
    ]
    
    val_pairs = [
        {
            "image_url": "https://example.com/val_image1.jpg",
            "text": "日落时分的海滩风景"
        },
    ]
    
    trainer = LDMTrainer(
        train_batch_size=1,
        eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        max_train_steps=10000,
        save_steps=1000,
        eval_steps=500,
        output_dir="./ldm_model"
    )
    
    trainer.prepare_data(train_pairs, val_pairs)
    trainer.prepare_training()
    trainer.train()
    
    # Example usage for inference
    ldm = CustomLDMInference(
        checkpoint_dir="./ldm_model/checkpoint-10000",
        scheduler_type="dpm++",
        device="cuda",
        torch_dtype=torch.float16
    )
    
    images = ldm.generate(
        prompt="一只可爱的猫咪在草地上玩耍",
        negative_prompt="模糊, 低质量",
        num_inference_steps=30,
        guidance_scale=7.5,
        num_images_per_prompt=4,
        seed=42,
        output_path="./outputs"
    )
    
    print(f"Successfully generated {len(images)} images")