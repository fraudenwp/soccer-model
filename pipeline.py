"""
Tüm veri hazırlama ve model eğitim adımlarını sırayla çalıştırır.

Kullanım:
    python pipeline.py                  # Tüm pipeline
    python pipeline.py --step elo       # Sadece ELO
    python pipeline.py --step training  # Sadece training_2
    python pipeline.py --step evaluate  # Sadece evaluation
    python pipeline.py --list           # Tüm adımları listele
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STEPS = {
    # Veri toplama
    "match_data":    "features/match_data.py",
    "standings":     "features/standings.py",
    "seasons_merge": "features/seasons_merge.py",
    # ELO
    "starting_elo":  "features/starting_elo.py",
    "elo":           "features/elo_update.py",
    "latest_elo":    "features/latest_elo.py",
    # Feature engineering
    "training_1":    "features/training_1.py",
    "training_2":    "features/training_2.py",
    "merge":         "features/merge_datasets.py",
    # Doğrulama
    "validate":      "features/data_validation.py",
    # Hyperparameter tuning (Optuna)
    "tune":          "analysis/optuna_tuning.py",
    # Feature selection / pruning (Phase 3)
    "prune":         "analysis/feature_selection.py",
    # Ensemble training
    "ensemble":      "TEST_2/train_ensemble.py",
    # Evaluation
    "evaluate":      "TEST_1/models_evaluation.py",
    # Cross validation
    "cv":            "analysis/walk_forward_cv.py",
    # Phase 3 Analysis
    "calibration":   "analysis/calibration_analysis.py",
    "shap":          "analysis/shap_analysis.py",
    "benchmark":     "analysis/model_benchmark.py",
    # Karşılaştırma
    "compare":       "analysis/compare_baseline_vs_improved.py",
}

STEP_ORDER = [
    "match_data", "standings", "seasons_merge",
    "starting_elo", "elo", "latest_elo",
    "training_1", "training_2", "merge",
    "validate",
]

TRAIN_STEPS = ["tune", "prune", "ensemble"]
EVAL_STEPS = ["evaluate", "cv", "compare"]
ANALYSIS_STEPS = ["calibration", "shap", "benchmark"]


def run_step(step_name: str) -> bool:
    script = STEPS[step_name]
    if not Path(script).exists():
        print(f"  [~] {script} bulunamadı, atlanıyor...")
        return True

    print(f"\n{'─'*60}")
    print(f"  [{step_name}] {script}")
    print(f"{'─'*60}")

    start = time.time()
    result = subprocess.run([sys.executable, script], capture_output=False)
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"  [!] {step_name} BAŞARISIZ ({elapsed:.1f}s)")
        return False

    print(f"  [+] {step_name} tamamlandı ({elapsed:.1f}s)")
    return True


def main():
    parser = argparse.ArgumentParser(description="Soccer Model Pipeline")
    parser.add_argument("--step", help="Çalıştırılacak adım (veya 'all')")
    parser.add_argument("--from-step", help="Bu adımdan itibaren çalıştır")
    parser.add_argument("--eval", action="store_true", help="Evaluation adımlarını da çalıştır")
    parser.add_argument("--train", action="store_true", help="Optuna tuning + Pruning + Ensemble eğitimi çalıştır")
    parser.add_argument("--analyze", action="store_true", help="Phase 3 analiz adımları (calibration, SHAP, benchmark)")
    parser.add_argument("--list", action="store_true", help="Tüm adımları listele")
    args = parser.parse_args()

    if args.list:
        print("Mevcut adımlar:")
        for name, script in STEPS.items():
            exists = "[+]" if Path(script).exists() else "[!]"
            print(f"  {exists} {name:15s} -> {script}")
        return

    start_total = time.time()

    if args.step:
        if args.step == "all":
            steps = STEP_ORDER + (TRAIN_STEPS if args.train else []) + (EVAL_STEPS if args.eval else []) + (ANALYSIS_STEPS if args.analyze else [])
        elif args.step in STEPS:
            steps = [args.step]
        else:
            print(f"[!] Bilinmeyen adım: {args.step}")
            print(f"   Mevcut: {', '.join(STEPS.keys())}")
            return
    elif args.from_step:
        if args.from_step not in STEP_ORDER:
            print(f"[!] Bilinmeyen adım: {args.from_step}")
            return
        idx = STEP_ORDER.index(args.from_step)
        steps = STEP_ORDER[idx:] + (TRAIN_STEPS if args.train else []) + (EVAL_STEPS if args.eval else []) + (ANALYSIS_STEPS if args.analyze else [])
    else:
        steps = STEP_ORDER + (TRAIN_STEPS if args.train else []) + (EVAL_STEPS if args.eval else []) + (ANALYSIS_STEPS if args.analyze else [])

    print("=" * 60)
    print("SOCCER MODEL PIPELINE")
    print("=" * 60)
    print(f"Adımlar: {' -> '.join(steps)}")

    failed = []
    for step in steps:
        if not run_step(step):
            failed.append(step)
            print(f"\n  [~] {step} başarısız, devam ediliyor...")

    elapsed = time.time() - start_total
    print(f"\n{'='*60}")
    print(f"Pipeline tamamlandı: {elapsed:.0f}s ({elapsed/60:.1f} dakika)")
    if failed:
        print(f"[!] Başarısız adımlar: {failed}")
    else:
        print("[+] Tüm adımlar başarılı!")


if __name__ == "__main__":
    main()
