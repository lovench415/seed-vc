import os
import sys
os.environ['HF_HUB_CACHE'] = './checkpoints/hf_cache'
import numpy as np
import torch
import soundfile as sf
import torch.multiprocessing as mp
import random
import librosa
import yaml
import argparse
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import glob
import time
from tqdm import tqdm
import shutil
import csv
import json
import logging
import accelerate
from optimizers import build_optimizer
from data.ft_dataset import build_ft_dataloader, FT_Dataset, collate
import hydra
from omegaconf import DictConfig

from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs
from accelerate.logging import get_logger

class Trainer:
    def __init__(
            self,
            config_path,
            pretrained_cfm_ckpt_path,
            pretrained_ar_ckpt_path,
            data_dir,
            run_name,
            batch_size=0,
            num_workers=0,
            steps=1000,
            save_interval=500,
            max_epochs=1000,
            train_cfm=True,
            train_ar=False,
            mixed_precision=None,
            lr=2e-5,
            log_every=10,
            lr_scheduler="exponential",
            warmup_steps=100,
            max_keep=5,
            val_dir=None,
            val_reference=None,
            val_loss_dir=None,
            val_repeats=4,
        ):
        self.config_path = config_path
        self.lr = lr
        self.lr_scheduler = lr_scheduler
        self.warmup_steps = warmup_steps
        self.max_keep = max_keep
        self.val_reference = val_reference
        self.val_files = []
        if val_dir or val_reference:
            exts = (".wav", ".flac", ".mp3", ".m4a", ".opus", ".ogg")
            if not val_dir or not val_reference or not os.path.isfile(val_reference):
                raise ValueError("Нужны оба параметра: --val-dir и --val-reference (файл)")
            self.val_files = sorted(p for p in glob.glob(os.path.join(val_dir, "*"))
                                    if p.lower().endswith(exts))
            if not self.val_files:
                raise ValueError("В --val-dir нет аудиофайлов: " + val_dir)
        self.step_limit, self.epoch_limit = steps, max_epochs
        self.mixed_precision = mixed_precision

        # Load configuration
        self.config = yaml.safe_load(open(config_path))

        # Setup logging directory
        self.log_dir = os.path.join("runs", run_name)
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir, exist_ok=True)
        shutil.copy(config_path, os.path.join(self.log_dir, os.path.basename(config_path)))

        # Setup accelerator
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True, broadcast_buffers=False)
        self.accelerator = Accelerator(
            project_dir=self.log_dir,
            split_batches=True,
            kwargs_handlers=[ddp_kwargs],
            mixed_precision=mixed_precision
        )
        self.device = self.accelerator.device

        # Initialize training parameters
        self._init_dataloader(
            data_dir=data_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            spect_params=self.config['mel_fn'],
            sr=self.config['sr'],
        )

        # Initialize models and optimizers
        self._init_models(train_cfm=train_cfm, train_ar=train_ar)

        # Load checkpoint if available
        self._load_checkpoint(pretrained_cfm_ckpt_path, pretrained_ar_ckpt_path)

        # Initialize training parameters
        self.iters = 0
        self.start_epoch = 0
        self.log_interval = log_every
        # FIX: продолжаем счётчики из своего чекпоинта, а не с нуля
        self._restore_progress(pretrained_cfm_ckpt_path, pretrained_ar_ckpt_path)
        self.max_steps = steps
        self.save_interval = save_interval
        self.max_epochs = max_epochs
        self._init_logging()
        self.data_dir, self.val_repeats = data_dir, max(val_repeats, 1)
        self.best_val = float("inf")
        history = os.path.join(self.log_dir, "val_metrics.csv")
        if os.path.exists(history):
            with open(history) as f:
                self.best_val = min((float(r["val_loss"]) for r in csv.DictReader(f)),
                                    default=self.best_val)
        self._init_validation(val_loss_dir)

    def _init_dataloader(self, data_dir, batch_size, num_workers, spect_params, sr):
        self.spect_params = spect_params
        self.sr = sr
        # Initialize dataloader
        self.train_dataloader = build_ft_dataloader(
            data_dir,
            spect_params,
            self.sr,
            batch_size=batch_size,
            num_workers=num_workers,
        )

    def _init_models(self, train_cfm=True, train_ar=False):
        """Initialize models and optimizers"""
        assert train_cfm or train_ar, "At least one model should be trained"
        self.train_cfm = train_cfm
        self.train_ar = train_ar
        # Initialize main model
        self._init_main_model(train_cfm=train_cfm, train_ar=train_ar)

        # Initialize optimizers
        self._init_optimizers()


    def _init_main_model(self, train_cfm=True, train_ar=False):
        """Initialize the main model"""
        with self.accelerator.main_process_first():
            cfg = DictConfig(self.config)
            self.model = hydra.utils.instantiate(cfg).to(self.device)
            for p in self.model.parameters():
                p.requires_grad = False
            if train_cfm:
                for p in self.model.cfm.parameters():
                    p.requires_grad = True
                for p in self.model.cfm_length_regulator.parameters():
                    p.requires_grad = True
            if train_ar:
                for p in self.model.ar.parameters():
                    p.requires_grad = True
                for p in self.model.ar_length_regulator.parameters():
                    p.requires_grad = True


    def _init_optimizers(self):
        """Initialize optimizers and schedulers"""
        from optimizers import build_single_optimizer
        self.optimizer, self.scheduler = build_single_optimizer(
            self.model,
            lr=self.lr,
        )
        if self.lr_scheduler == "cosine":
            from optimizers import build_cosine_scheduler
            total = min(self.step_limit, self.epoch_limit * len(self.train_dataloader))
            self.scheduler = build_cosine_scheduler(self.optimizer, total, self.warmup_steps)
        self.optimizer = self.accelerator.prepare(self.optimizer)
        self.scheduler = self.accelerator.prepare(self.scheduler)

    def _find_checkpoint(self, name_pattern):
        """Return the checkpoint with the highest step (never deletes anything)"""
        found = glob.glob(os.path.join(self.log_dir, name_pattern))
        if not found:
            return None
        return max(found, key=lambda x: int(x.split("_")[-1].split(".")[0]))

    def _load_checkpoint(self, pretrained_cfm_ckpt_path, pretrained_ar_ckpt_path):
        """Load checkpoint if available"""
        cfm_checkpoint_path = pretrained_cfm_ckpt_path or self._find_checkpoint("CFM_epoch_*_step_*.pth")
        ar_checkpoint_path = pretrained_ar_ckpt_path or self._find_checkpoint("AR_epoch_*_step_*.pth")

        with self.accelerator.main_process_first():
            if cfm_checkpoint_path:
                print(f"Loading CFM checkpoint from {cfm_checkpoint_path}")
            if ar_checkpoint_path:
                print(f"Loading AR checkpoint from {ar_checkpoint_path}")
            self.model.load_checkpoints(cfm_checkpoint_path=cfm_checkpoint_path, ar_checkpoint_path=ar_checkpoint_path)
        self.model = self.accelerator.prepare(self.model)

    def _restore_progress(self, pretrained_cfm_ckpt_path, pretrained_ar_ckpt_path):
        """Restore step and epoch counters from checkpoints of this run"""
        for enabled, prefix, pretrained in (
                (self.train_cfm, "CFM", pretrained_cfm_ckpt_path),
                (self.train_ar, "AR", pretrained_ar_ckpt_path),
        ):
            if not enabled or pretrained:
                continue
            path = self._find_checkpoint(prefix + "_epoch_*_step_*.pth")
            if path:
                state = torch.load(path, map_location="cpu")
                if state["iters"] > self.iters:
                    self.iters = state["iters"]
                    self.start_epoch = state["epoch"]
                print(f"Resuming {prefix} from step {state['iters']}")

    def _set_train_mode(self):
        """Frozen modules must stay in eval mode (BatchNorm, dropout)"""
        self.model.train()
        model = self.accelerator.unwrap_model(self.model)
        for name in ("content_extractor_wide", "content_extractor_narrow",
                     "style_encoder", "vocoder"):
            getattr(model, name).eval()

    def filter_state_dict_shapes(self, params, model):
        model_state_dict = model.state_dict()
        filtered_state_dict = {
            k: v
            for k, v in params.items()
            if k in model_state_dict and v.shape == model_state_dict[k].shape
        }
        skipped_keys = set(params.keys()) - set(filtered_state_dict.keys())
        if skipped_keys:
            print(
                f"Warning: Skipped loading some keys due to shape mismatch: {skipped_keys}"
            )
        return filtered_state_dict, skipped_keys

    def train(self):
        """Main training loop"""
        if self.iters == 0:
            self._validate()
            self._generate_samples()  # точка отсчёта до обучения
        for epoch in range(self.start_epoch, self.start_epoch + 1000):
            epoch_start_time = time.time()

            try:
                self.train_dataloader.sampler.set_epoch(epoch)
            except AttributeError:
                pass

            self._set_train_mode()

            for i, batch in enumerate(tqdm(self.train_dataloader)):
                # Process batch
                self._process_batch(epoch, i, batch)
                if self.iters >= self.max_steps and self.accelerator.is_main_process:
                    print("Reached max steps, stopping training")
                    self._save_checkpoint(epoch)
                    exit()

            # Log epoch completion
            if self.accelerator.is_main_process:
                print(f"Epoch {epoch} completed in {time.time() - epoch_start_time:.2f} seconds")

            if epoch + 1 >= self.max_epochs and self.accelerator.is_main_process:
                print("Reached max epochs, stopping training")
                self._save_checkpoint(epoch)
                exit()

    def _process_batch(self, epoch, i, batch):
        """Process a single batch"""
        # Move batch to device
        waves, mels, wave_lens, mel_lens = batch
        # Resample to 16kHz for ASR models
        waves_16k = torchaudio.functional.resample(waves, self.sr, 16000)
        wave_lengths_16k = (wave_lens.float() * 16000 / self.sr).long()

        # Forward pass and loss calculation
        with self.accelerator.autocast():
            loss_ar, loss_cfm = self.model(
                waves_16k.to(self.device),
                mels.to(self.device),
                wave_lengths_16k.to(self.device),
                mel_lens.to(self.device),
                forward_ar=self.train_ar,
                forward_cfm=self.train_cfm,
            )

            loss = loss_ar + loss_cfm

            self.accelerator.backward(loss)

            grad_norm_g = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 1000.0
            )
            self.optimizer.step()
            self.scheduler.step(self.iters)
            self.optimizer.zero_grad()

        # Log training progress
        self._log_training_progress(epoch, i, loss, loss_ar, loss_cfm, grad_norm_g)

        # Save checkpoint
        if self.iters != 0 and self.iters % self.save_interval == 0 and self.accelerator.is_main_process:
            self._save_checkpoint(epoch)

        # Increment iteration counter
        self.iters += 1

    def _init_logging(self):
        """Console + train.log + metrics.csv + TensorBoard (if installed)"""
        self.logger = logging.getLogger("train_v2." + self.log_dir)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.writer = None
        self._sums, self._count, self._since = [0.0, 0.0, 0.0], 0, time.time()
        if not self.accelerator.is_main_process:
            return
        fmt = logging.Formatter("%(asctime)s %(message)s")
        for handler in (logging.StreamHandler(sys.stdout),
                        logging.FileHandler(os.path.join(self.log_dir, "train.log"), encoding="utf-8")):
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(os.path.join(self.log_dir, "tensorboard"), purge_step=self.iters or None)
        except ImportError:
            self.logger.info("tensorboard не установлен, пишу только train.log и metrics.csv")

    def _log_training_progress(self, epoch, i, loss, loss_ar, loss_cfm, grad_norm_g):
        """Average metrics over log_interval steps and write them out"""
        for k, value in enumerate((loss, loss_ar, loss_cfm)):
            self._sums[k] += value.item()
        self._count += 1
        if self.iters % self.log_interval != 0 or not self.accelerator.is_main_process:
            return

        row = {
            "step": self.iters,
            "epoch": epoch,
            "loss": self._sums[0] / self._count,
            "loss_ar": self._sums[1] / self._count,
            "loss_cfm": self._sums[2] / self._count,
            "grad_norm": float(grad_norm_g),
            "lr": self.scheduler.get_last_lr()[0],
            "sec_per_step": (time.time() - self._since) / self._count,
        }
        self.logger.info(
            "epoch %(epoch)d step %(step)d loss %(loss).4f ar %(loss_ar).4f cfm %(loss_cfm).4f "
            "grad %(grad_norm).3f lr %(lr).2e %(sec_per_step).2f s/step" % row)

        path = os.path.join(self.log_dir, "metrics.csv")
        new_file = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                out.writeheader()
            out.writerow(row)
        if self.writer:
            for key, value in row.items():
                if key not in ("step", "epoch"):
                    self.writer.add_scalar("train/" + key, value, self.iters)
            self.writer.flush()
        self._sums, self._count, self._since = [0.0, 0.0, 0.0], 0, time.time()

    def _init_validation(self, val_loss_dir):
        """Held-out data for validation loss (batch of 1, fixed order)"""
        self.val_data = None
        if not val_loss_dir:
            return
        val_abs = os.path.abspath(val_loss_dir)
        data_abs = os.path.abspath(self.data_dir)
        if os.path.commonpath([val_abs, data_abs]) in (val_abs, data_abs):
            raise ValueError("--val-loss-dir не должен пересекаться с --dataset-dir")
        data = FT_Dataset(val_loss_dir, self.spect_params, self.sr)
        # иначе загрузчик заменит неподходящий файл случайным
        data.data = sorted(p for p in data.data if 1.0 <= librosa.get_duration(path=p) <= 30.0)
        if not data.data:
            raise ValueError("В --val-loss-dir нет записей длиной 1-30 с")
        self.val_data = data

    def _validate(self):
        """Loss on held-out files with the same noise, t and prompt at every step"""
        if self.val_data is None or not self.accelerator.is_main_process:
            return
        model = self.accelerator.unwrap_model(self.model)
        device = self.accelerator.device
        was_training = model.training
        model.eval()
        total_ar, total_cfm, n = 0.0, 0.0, 0
        try:
            with torch.no_grad(), torch.random.fork_rng(
                    devices=[device] if device.type == "cuda" else []):
                for idx in range(len(self.val_data)):
                    waves, mels, wave_lens, mel_lens = collate([self.val_data[idx]])
                    waves_16k = torchaudio.functional.resample(waves, self.sr, 16000)
                    lens_16k = (wave_lens.float() * 16000 / self.sr).long()
                    for r in range(self.val_repeats):
                        torch.manual_seed(1000 * idx + r)
                        with self.accelerator.autocast():
                            loss_ar, loss_cfm = model(
                                waves_16k.to(device), mels.to(device),
                                lens_16k.to(device), mel_lens.to(device),
                                forward_ar=self.train_ar, forward_cfm=self.train_cfm)
                        total_ar += float(loss_ar)
                        total_cfm += float(loss_cfm)
                        n += 1
            row = {"step": self.iters, "val_loss": (total_ar + total_cfm) / n,
                   "val_loss_ar": total_ar / n, "val_loss_cfm": total_cfm / n}
            best = "" if row["val_loss"] >= self.best_val else " (лучший)"
            self.best_val = min(self.best_val, row["val_loss"])
            self.logger.info("VAL step %d loss %.4f ar %.4f cfm %.4f%s" % (*row.values(), best))
            path = os.path.join(self.log_dir, "val_metrics.csv")
            new_file = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                out = csv.DictWriter(f, fieldnames=list(row))
                if new_file:
                    out.writeheader()
                out.writerow(row)
            if self.writer:
                for key in ("val_loss", "val_loss_ar", "val_loss_cfm"):
                    self.writer.add_scalar("val/" + key, row[key], self.iters)
                self.writer.flush()
        except Exception:
            self.logger.exception("Ошибка валидации, обучение продолжается")
        finally:
            if was_training:
                self._set_train_mode()

    def _generate_samples(self):
        """Convert fixed validation phrases with the current weights"""
        if not self.val_files or not self.accelerator.is_main_process:
            return
        model = self.accelerator.unwrap_model(self.model)
        device = self.accelerator.device
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        out_dir = os.path.join(self.log_dir, "samples", "step_%06d" % self.iters)
        os.makedirs(out_dir, exist_ok=True)
        was_training = model.training
        model.eval()
        ar = model.ar.model
        saved = (ar.max_seq_len, ar.max_batch_size)
        try:
            # fork_rng: примеры не влияют на случайность обучения
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                if self.train_ar:
                    model.setup_ar_caches(max_batch_size=1, max_seq_len=4096,
                                          dtype=dtype, device=device)
                for source in self.val_files:
                    torch.manual_seed(1234)  # один и тот же шум на всех шагах
                    audio = None
                    for _, full in model.convert_voice_with_streaming(
                            source, self.val_reference, diffusion_steps=30,
                            convert_style=self.train_ar, device=device,
                            dtype=dtype, stream_output=True):
                        audio = full if full is not None else audio
                    name = os.path.splitext(os.path.basename(source))[0] + ".wav"
                    sf.write(os.path.join(out_dir, name), np.asarray(audio[1], dtype=np.float32), audio[0])
            self.logger.info("samples saved to " + out_dir)
        except Exception:
            self.logger.exception("Не удалось сгенерировать примеры, обучение продолжается")
        finally:
            # без сброса KV-кеш AR попал бы в обучающий проход
            for layer in ar.layers:
                layer.attention.kv_cache = None
            ar.max_seq_len, ar.max_batch_size = saved
            if was_training:
                self._set_train_mode()

    def _save_checkpoint(self, epoch):
        """Save model checkpoint"""
        print('Saving checkpoint...')
        if self.train_ar:
            state = {
                'net': {
                    'ar': self.accelerator.unwrap_model(self.model).ar.state_dict(),
                    'length_regulator': self.accelerator.unwrap_model(self.model).ar_length_regulator.state_dict(),
                },
                'iters': self.iters,
                'epoch': epoch,
            }
            save_path = os.path.join(self.log_dir, 'AR_epoch_%05d_step_%05d.pth' % (epoch, self.iters))
            torch.save(state, save_path)
            print(f"Saved AR checkpoint to {save_path}")

            # Find all checkpoints and remove old ones
            self._remove_old_checkpoints("AR_epoch_*_step_*.pth", max_keep=self.max_keep)
        if self.train_cfm:
            state = {
                'net': {
                    'cfm': self.accelerator.unwrap_model(self.model).cfm.state_dict(),
                    'length_regulator': self.accelerator.unwrap_model(self.model).cfm_length_regulator.state_dict(),
                },
                'iters': self.iters,
                'epoch': epoch,
            }
            save_path = os.path.join(self.log_dir, 'CFM_epoch_%05d_step_%05d.pth' % (epoch, self.iters))
            torch.save(state, save_path)
            print(f"Saved CFM checkpoint to {save_path}")

            # Find all checkpoints and remove old ones
            self._remove_old_checkpoints("CFM_epoch_*_step_*.pth", max_keep=self.max_keep)
        self._validate()
        self._generate_samples()

    def _remove_old_checkpoints(self, name_pattern, max_keep=1):
        """Remove old checkpoints"""
        checkpoints = glob.glob(os.path.join(self.log_dir, name_pattern))
        if max_keep > 0 and len(checkpoints) > max_keep:
            # Sort by step
            checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
            # Remove all except last 1
            for cp in checkpoints[:-max_keep]:
                os.remove(cp)

def main(args):
    trainer = Trainer(
        config_path=args.config,
        pretrained_cfm_ckpt_path=args.pretrained_cfm_ckpt,
        pretrained_ar_ckpt_path=args.pretrained_ar_ckpt,
        data_dir=args.dataset_dir,
        run_name=args.run_name,
        batch_size=args.batch_size,
        steps=args.max_steps,
        max_epochs=args.max_epochs,
        save_interval=args.save_every,
        num_workers=args.num_workers,
        train_cfm=args.train_cfm,
        train_ar=args.train_ar,
        lr=args.lr,
        log_every=args.log_every,
        lr_scheduler=args.lr_scheduler,
        warmup_steps=args.warmup_steps,
        max_keep=args.max_keep,
        val_dir=args.val_dir,
        val_reference=args.val_reference,
        val_loss_dir=args.val_loss_dir,
        val_repeats=args.val_repeats,
    )
    if trainer.accelerator.is_main_process:
        trainer.logger.info("args " + json.dumps(vars(args)))
    trainer.train()
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/v2/vc_wrapper.yaml')
    parser.add_argument('--pretrained-cfm-ckpt', type=str, default=None)
    parser.add_argument('--pretrained-ar-ckpt', type=str, default=None)
    parser.add_argument('--dataset-dir', type=str, default='/path/to/dataset')
    parser.add_argument('--run-name', type=str, default='my_run')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--max-epochs', type=int, default=1000)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--log-every', type=int, default=10, help='Steps between log records')
    parser.add_argument('--max-keep', type=int, default=5, help='Checkpoints to keep, 0 = all')
    parser.add_argument('--val-dir', type=str, help='Folder with validation source phrases')
    parser.add_argument('--val-reference', type=str, help='Reference voice file for validation')
    parser.add_argument('--val-loss-dir', type=str, help='Held-out audio for validation loss')
    parser.add_argument('--val-repeats', type=int, default=4, help='Noise/t samples per file')
    parser.add_argument('--lr-scheduler', choices=['exponential', 'cosine'], default='exponential')
    parser.add_argument('--warmup-steps', type=int, default=100, help='Warmup steps for cosine')
    parser.add_argument('--lr', type=float, default=2e-5, help='Learning rate')
    parser.add_argument('--train-cfm', action='store_true', help='Train CFM model')
    parser.add_argument('--train-ar', action='store_true', help='Train AR model')
    args = parser.parse_args()
    main(args)
