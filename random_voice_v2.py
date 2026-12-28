#!/usr/bin/env python3
"""Seed-VC V2: конвертация в случайный голос без аудио-референса.

Запускать из корня репозитория seed-vc.

1) Один раз собрать банк эмбеддингов из записей разных людей:
    python random_voice_v2.py --build-bank ./dataset
2) Конвертировать:
    python random_voice_v2.py --source in.wav --output out.wav --seed 42

Один и тот же --seed и банк дают один и тот же эмбеддинг голоса.
"""
import argparse
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml
from hydra.utils import instantiate
from omegaconf import DictConfig

EXTS = {".wav", ".flac", ".mp3", ".m4a", ".opus", ".ogg"}


def load_model(cfm_path, device):
    cfg = DictConfig(yaml.safe_load(open("configs/v2/vc_wrapper.yaml")))
    model = instantiate(cfg)
    model.load_checkpoints(cfm_checkpoint_path=cfm_path)
    return model.to(device).eval()


@torch.no_grad()
def build_bank(model, folder, limit, device):
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)
    random.Random(0).shuffle(files)
    styles = []
    for path in files:
        wave = librosa.load(path, sr=16000)[0]
        if len(wave) < 16000 * 3:  # короткие клипы дают шумный эмбеддинг
            continue
        wave = torch.from_numpy(wave[:16000 * 20])[None].to(device)
        styles.append(model.compute_style(wave).float().cpu())
        if len(styles) == limit:
            break
    if len(styles) < 3:
        raise SystemExit("Нужно хотя бы 3 записи длиной от 3 секунд.")
    return torch.cat(styles)


def random_style(bank, seed):
    """Смесь трёх случайных голосов со средней для них нормой."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(bank), 3, replace=False)
    weights = torch.tensor(rng.dirichlet([1, 1, 1]), dtype=torch.float32)
    picked = bank[idx.tolist()]
    mix = (weights[:, None] * picked).sum(0, keepdim=True)
    return mix * picked.norm(dim=1).mean() / mix.norm()


@torch.no_grad()
def convert(model, source, style, args, device):
    wave = librosa.load(source, sr=model.sr)[0]
    wave_16k = librosa.resample(wave, orig_sr=model.sr, target_sr=16000)
    mel = model.mel_fn(torch.from_numpy(wave)[None].to(device))
    style = style.to(device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    torch.manual_seed(args.seed)
    with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
        content = model._process_content_features(
            torch.from_numpy(wave_16k)[None].to(device))
        cond, _ = model.cfm_length_regulator(
            content, ylens=torch.LongTensor([mel.size(2)]).to(device))

        window = model.sr // model.hop_size * 25
        overlap = model.overlap_frame_len
        overlap_wave = overlap * model.hop_size
        no_prompt = mel[:, :, :0]  # пустая подсказка вместо референса

        pieces, previous, start = [], None, 0
        while start < cond.size(1):
            chunk = cond[:, start:start + window]
            last = start + window >= cond.size(1)
            out_mel = model.cfm.inference(
                chunk, torch.LongTensor([chunk.size(1)]).to(device),
                no_prompt, style, args.steps,
                inference_cfg_rate=[args.intelligibility, args.similarity])
            out = model.vocoder(out_mel.float()).squeeze().float().cpu().numpy()
            if previous is not None:
                out = model.crossfade(previous, out, overlap_wave)
            if last:
                pieces.append(out)
                break
            pieces.append(out[:-overlap_wave])
            previous = out[-overlap_wave:]
            start += window - overlap
    return np.concatenate(pieces)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-bank", type=Path, help="папка с голосами")
    ap.add_argument("--bank", type=Path, default=Path("voice_bank.pt"))
    ap.add_argument("--bank-size", type=int, default=500)
    ap.add_argument("--source")
    ap.add_argument("--output", default="out.wav")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--intelligibility", type=float, default=0.7)
    ap.add_argument("--similarity", type=float, default=0.7)
    ap.add_argument("--cfm-checkpoint-path")
    args = ap.parse_args()
    if not args.build_bank and not args.source:
        ap.error("нужен --build-bank или --source")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.cfm_checkpoint_path, device)

    if args.build_bank:
        bank = build_bank(model, args.build_bank, args.bank_size, device)
        torch.save(bank, args.bank)
        print(f"Сохранено эмбеддингов: {len(bank)} в {args.bank}")
    if args.source:
        if args.seed is None:
            args.seed = random.randrange(100000)
        style = random_style(torch.load(args.bank), args.seed)
        audio = convert(model, args.source, style, args, device)
        sf.write(args.output, audio, model.sr)
        print(f"Готово: {args.output}, seed={args.seed}")


if __name__ == "__main__":
    main()
