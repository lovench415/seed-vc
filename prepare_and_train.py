#!/usr/bin/env python3
"""Подготовка датасета и запуск обучения Seed-VC (V1 или V2).

Запускать из корня репозитория seed-vc:
    python prepare_and_train.py --input ./ds1 ./ds2 --run-name my_voice

Каждый --input: папка с аудио или папка/файл с metadata.csv (имя|текст или имя|текст|диктор).
Текст для Seed-VC не нужен, из CSV берутся только имена файлов.
"""
import argparse
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

EXTS = {".wav", ".flac", ".mp3", ".m4a", ".opus", ".ogg"}
SR = 22050  # для 44k-конфига укажите --sr 44100
MIN_SEC, MAX_SEC = 1.0, 30.0  # Seed-VC принимает 1–30 с


def split_audio(y, top_db, sr):
    """Режет по паузам и склеивает соседние куски до MAX_SEC."""
    max_len, min_len = int(MAX_SEC * sr), int(MIN_SEC * sr)
    parts = []
    for start, end in librosa.effects.split(y, top_db=top_db):
        # слишком длинный участок без пауз режем принудительно
        for s in range(start, end, max_len):
            parts.append((s, min(s + max_len, end)))

    merged = []
    for s, e in parts:
        if merged and e - merged[-1][0] <= max_len and s - merged[-1][1] < sr:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [y[s:e] for s, e in merged if e - s >= min_len]


def list_files(src):
    """Пары (аудиофайл, диктор) одного датасета; диктор None, если неизвестен."""
    meta = src if src.is_file() else src / "metadata.csv"
    root = meta.parent if src.is_file() else src
    found = sorted(p for p in root.rglob("*") if p.suffix.lower() in EXTS)
    if not meta.is_file():
        return [(p, None) for p in found]

    index = {}
    for p in found:
        for key in (p.stem, p.name):
            if index.setdefault(key, p) != p:
                index[key] = None  # одинаковые имена в разных папках

    files, missing, ambiguous = [], 0, 0
    for line in meta.read_text(encoding="utf-8-sig").splitlines():
        cols = line.split("|")
        name = cols[0].strip()
        speaker = cols[2].strip() if len(cols) > 2 else None
        if not name:
            continue
        name = Path(name).name
        if name not in index:
            missing += 1
        elif index[name] is None:
            ambiguous += 1
        else:
            files.append((index[name], speaker or None))
    if missing or ambiguous:
        print(f"{meta}: не найдено {missing}, неоднозначных имён {ambiguous}")
    return list(dict(files).items())


def limit_per_speaker(files, limit):
    """Оставляет не больше limit случайных файлов на диктора (по всем датасетам)."""
    order = list(range(len(files)))
    random.Random(42).shuffle(order)
    taken, keep, unknown = {}, [], 0
    for k in order:
        speaker = files[k][3]
        if speaker is None:
            unknown += 1
        elif taken.get(speaker, 0) >= limit:
            continue
        else:
            taken[speaker] = taken.get(speaker, 0) + 1
        keep.append(k)
    print(f"Лимит {limit} на диктора: дикторов {len(taken)}, "
          f"файлов {len(keep)} из {len(files)}")
    if unknown:
        print(f"Без метки диктора (лимит не применён): {unknown}")
    return [files[k] for k in sorted(keep)]


def process_file(job, sr, top_db):
    """Декодирует, режет и сохраняет один файл."""
    n, i, path, out, is_val = job
    try:
        y, _ = librosa.load(path, sr=sr, mono=True)
    except Exception as err:
        return is_val, 0, 0.0, f"Пропущен {path}: {err!r}"
    chunks = split_audio(y, top_db, sr)
    if is_val:  # из длинной записи берём не больше 3 фрагментов
        chunks = chunks[:3]
    saved, seconds = 0, 0.0
    for j, chunk in enumerate(chunks):
        peak = np.max(np.abs(chunk))
        if peak < 0.01:  # практически тишина
            continue
        sf.write(out / f"{n:02d}_{i:07d}_{j:04d}.wav", chunk / peak * 0.95, sr)
        saved += 1
        seconds += len(chunk) / sr
    return is_val, saved, seconds, None


def prepare(sources, dst, top_db, val_count=0, max_per_speaker=0, sr=SR, workers=0):
    if dst.exists() and any(dst.iterdir()):
        sys.exit(f"Папка {dst} не пуста. Укажите другую или используйте --skip-prepare.")
    val_dst = dst.with_name(dst.name + "_val")
    if val_dst.exists() and any(val_dst.iterdir()):
        sys.exit(f"Папка {val_dst} не пуста. Удалите её или задайте другой --dataset.")
    dst.mkdir(parents=True, exist_ok=True)

    files = []
    for n, src in enumerate(sources):
        found = list_files(src)
        print(f"Датасет {n} ({src}): файлов {len(found)}")
        files += [(n, i, p, spk) for i, (p, spk) in enumerate(found)]
    if max_per_speaker > 0:
        files = limit_per_speaker(files, max_per_speaker)

    # Откладываем записи целиком и не больше 20% файлов; seed даёт то же деление
    n_val = min(val_count, len(files) // 5)
    order = list(range(len(files)))
    random.Random(42).shuffle(order)
    held_out, val_done = set(order[:n_val]), 0
    if n_val:
        val_dst.mkdir(parents=True, exist_ok=True)
    elif val_count:
        print("Файлов меньше 5: валидационная выборка не отложена")

    jobs = [(n, i, path, val_dst if k in held_out else dst, k in held_out)
            for k, (n, i, path, _) in enumerate(files)]
    work = partial(process_file, sr=sr, top_db=top_db)
    workers = workers or os.cpu_count() or 1
    print(f"Обработка в {workers} процессов")

    count, total = 0, 0.0
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    results = pool.map(work, jobs, chunksize=16) if pool else map(work, jobs)
    for k, (is_val, saved, seconds, error) in enumerate(results, 1):
        if error:
            print(error)
        if is_val:
            val_done += saved
        else:
            count += saved
            total += seconds
        if k % 1000 == 0:
            print(f"Обработано {k}/{len(files)}")
    if pool:
        pool.shutdown()
    print(f"Файлов: {len(files)}, фрагментов: {count}, всего {total / 60:.1f} мин")
    if n_val:
        print(f"Отложено для валидации: файлов {n_val}, фрагментов {val_done} в {val_dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, nargs="+",
                    help="один или несколько датасетов")
    ap.add_argument("--dataset", type=Path, default=Path("dataset"))
    ap.add_argument("--run-name", default="my_voice")
    ap.add_argument("--version", choices=["v1", "v2"], default="v2")
    ap.add_argument("--config", default="configs/presets/"
                    "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
                    help="конфиг для V1")
    ap.add_argument("--model", choices=["cfm", "ar"], default="cfm")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10, help="число эпох")
    ap.add_argument("--sr", type=int, default=SR, help="частота нарезки")
    ap.add_argument("--lr", type=float, default=2e-5, help="только для V2")
    ap.add_argument("--lr-scheduler", choices=["exponential", "cosine"],
                    default="exponential", help="только для V2")
    ap.add_argument("--warmup-steps", type=int, default=100, help="для cosine")
    ap.add_argument("--max-keep", type=int, default=5, help="0 = все (V2)")
    ap.add_argument("--val-dir", help="контрольные фразы (V2)")
    ap.add_argument("--val-reference", help="референс для них (V2)")
    ap.add_argument("--val-loss-dir", help="отложенные записи для val loss (V2)")
    ap.add_argument("--val-count", type=int, default=30,
                    help="сколько исходных файлов отложить для валидации, 0 = нисколько")
    ap.add_argument("--max-per-speaker", type=int, default=0,
                    help="максимум файлов на диктора, 0 = без ограничения")
    ap.add_argument("--workers", type=int, default=0,
                    help="процессов для подготовки, 0 = по числу ядер")
    ap.add_argument("--top-db", type=float, default=40, help="порог тишины")
    ap.add_argument("--skip-prepare", action="store_true")
    args = ap.parse_args()

    if not Path("train_v2.py").exists():
        sys.exit("train_v2.py не найден: запустите скрипт из корня seed-vc.")
    if not args.skip_prepare:
        if not args.input or not all(p.exists() for p in args.input):
            sys.exit("Укажите существующие папки или CSV через --input.")
        prepare(args.input, args.dataset, args.top_db,
                0 if args.val_loss_dir else args.val_count,
                args.max_per_speaker, args.sr, args.workers)
        # отметка, что подготовка дошла до конца
        args.dataset.with_name(args.dataset.name + ".done").touch()
    if not any(args.dataset.glob("*.*")):
        sys.exit("Датасет пуст.")

    # Репозиторий V2 не везде учитывает --max-epochs, поэтому задаём шаги
    n_files = sum(p.suffix.lower() in EXTS for p in args.dataset.rglob("*"))
    if not n_files or args.epochs < 1 or args.batch_size < 1:
        sys.exit("Нужны аудиофайлы, --epochs >= 1 и --batch-size >= 1.")
    per_epoch = math.ceil(n_files / args.batch_size)
    steps = per_epoch * args.epochs
    print(f"Фрагментов: {n_files}, шагов в эпохе: {per_epoch}, всего: {steps}")

    if args.version == "v1":
        head = [sys.executable, "train.py", "--config", args.config]
        run_name = f"{args.run_name}_v1"
    else:
        head = ["accelerate", "launch", "train_v2.py"]
        run_name = f"{args.run_name}_{args.model}"

    cmd = head + [
        "--dataset-dir", str(args.dataset),
        "--run-name", run_name,
        "--batch-size", str(args.batch_size),
        "--max-steps", str(steps),
        "--max-epochs", str(args.epochs + 1),
        "--save-every", "500",
        "--num-workers", "6",
    ]
    if args.version == "v2":
        cmd.append(f"--train-{args.model}")
        if args.lr != 2e-5:  # флаг есть только в исправленном train_v2.py
            cmd += ["--lr", str(args.lr)]
        if args.lr_scheduler == "cosine":
            cmd += ["--lr-scheduler", "cosine",
                    "--warmup-steps", str(args.warmup_steps)]
    if args.version == "v2":
        if args.max_keep != 5:
            cmd += ["--max-keep", str(args.max_keep)]
        if args.val_dir or args.val_reference:
            cmd += ["--val-dir", str(args.val_dir),
                    "--val-reference", str(args.val_reference)]
    val_dst = args.dataset.with_name(args.dataset.name + "_val")
    if not args.val_loss_dir and val_dst.is_dir() and any(val_dst.glob("*.wav")):
        args.val_loss_dir = str(val_dst)
    if args.version == "v2" and args.val_loss_dir:
        cmd += ["--val-loss-dir", args.val_loss_dir]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
