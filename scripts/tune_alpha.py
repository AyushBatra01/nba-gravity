"""Draft fixed-geometry alpha experiment. Run: python scripts/tune_alpha.py.

PAUSED WORK — December 18, 2026: This script is intentionally unfinished and
was left uncommitted as a work-in-progress draft. Review it before committing.
To resume: review game selection, splits, the alpha grid, and the two-sample
stability diagnostic. Keep final test evaluation off until settings are settled.

Choose settings below before comparing validation results. Enable the final test
only after settling on the alpha grid and model assumptions.
"""

import csv
import json
import sys
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from src.event import Season
from src.model import GravityConfig


# Pin the current 31 games so adding files does not change this experiment.
# Starting point, not a guarantee of statistical precision: 21 train / 6 val /
# 4 test games. Check player coverage and validation results before expanding.
GAME_IDS = [
    "0021500022",
    "0021500035",
    "0021500038",
    "0021500070",
    "0021500093",
    "0021500104",
    "0021500120",
    "0021500123",
    "0021500176",
    "0021500212",
    "0021500234",
    "0021500261",
    "0021500262",
    "0021500277",
    "0021500298",
    "0021500300",
    "0021500331",
    "0021500336",
    "0021500341",
    "0021500389",
    "0021500393",
    "0021500405",
    "0021500418",
    "0021500424",
    "0021500438",
    "0021500453",
    "0021500517",
    "0021500558",
    "0021500559",
    "0021500634",
    "0021500652",
]
CORE_TEAM_IDS = {1610612744, 1610612760, 1610612739, 1610612746}  # GSW, OKC, CLE, LAC
SPLIT_SEED = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.20  # The remaining games form the test set.
ALPHAS = np.logspace(-6, -2, 9)
# CONFIG = GravityConfig(rim_weight=0.2, decay_power=2.0)
CONFIG = GravityConfig(rim_weight=0.25, decay_power=1.5)
RUN_FINAL_TEST = True
RUN_STABILITY = True
BOOTSTRAP_SEED = 43


def load_games():
    """Select games and deduplicate by game ID before splitting."""
    games = {}
    for game_id in sorted(set(GAME_IDS)):
        path = BASE_DIR / "games" / f"{game_id}.json"
        with path.open() as file:
            game = json.load(file)
        if str(game["gameid"]) != game_id:
            raise ValueError(f"Game ID in {path.name} does not match {game_id}.")
        games[game_id] = game
    return [games[game_id] for game_id in sorted(games)]


def split_games(games):
    """Make a reproducible, disjoint split by whole games."""
    if not (0 < TRAIN_FRACTION < 1 and 0 < VAL_FRACTION < 1 - TRAIN_FRACTION):
        raise ValueError("Train and validation fractions must leave room for test games.")
    indices = np.random.default_rng(SPLIT_SEED).permutation(len(games))
    n_train = int(len(games) * TRAIN_FRACTION)
    n_val = int(len(games) * VAL_FRACTION)
    if min(n_train, n_val, len(games) - n_train - n_val) < 1:
        raise ValueError("Not enough games for three nonempty splits; select more games.")
    shuffled = [games[index] for index in indices]
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


def normal_terms(season):
    """Build terms once for this dataset and the fixed geometry."""
    return season.normal_equation_terms(
        rim_weight=CONFIG.rim_weight,
        decay_power=CONFIG.decay_power,
        eps=CONFIG.eps,
    )


def fit_from_terms(terms, num_coordinates, alpha):
    """Temporary experiment helper; could move to src when reused elsewhere."""
    AtA, Atb, _, player_ids = terms
    regularizer = num_coordinates * alpha * np.eye(len(player_ids))
    values = np.linalg.solve(AtA + regularizer, Atb)
    return dict(zip(player_ids, values))



def cache_game_terms(train):
    """Cache each processed game's contributions in the training player order."""
    cached = []
    for game in train.games:
        AtA = np.zeros((len(train.player_list), len(train.player_list)))
        Atb = np.zeros(len(train.player_list))
        btb = 0.0
        players = set()
        num_coordinates = 0
        for event in game.events:
            for moment in event.moments:
                indices, local_AtA, local_Atb, local_btb = moment.local_normal_equation_terms(
                    train.id_to_index,
                    rim_weight=CONFIG.rim_weight,
                    decay_power=CONFIG.decay_power,
                    eps=CONFIG.eps,
                )
                AtA[np.ix_(indices, indices)] += local_AtA
                Atb[indices] += local_Atb
                btb += local_btb
                players.update(moment.attractor_ids)
                num_coordinates += 10
        cached.append({
            "terms": (AtA, Atb, btb, train.player_list),
            "num_coordinates": num_coordinates,
            "players": players,
        })
    return cached


def combine_game_terms(cached, indices):
    """Sum cached contributions; repeated indices count repeated games."""
    first = cached[0]["terms"]
    AtA = np.zeros_like(first[0])
    Atb = np.zeros_like(first[1])
    btb = 0.0
    num_coordinates = 0
    players = set()
    for index in indices:
        game = cached[index]
        AtA += game["terms"][0]
        Atb += game["terms"][1]
        btb += game["terms"][2]
        num_coordinates += game["num_coordinates"]
        players.update(game["players"])
    if num_coordinates == 0:
        raise ValueError("Sample has no usable moments.")
    return {
        "terms": (AtA, Atb, btb, first[3]),
        "num_coordinates": num_coordinates,
        "players": players,
    }


def stability_scores(samples, alpha, core_player_ids):
    """Compare two bootstrap fits, not an interval or uncertainty estimate."""
    fits = [fit_from_terms(s["terms"], s["num_coordinates"], alpha) for s in samples]
    # Missing players are excluded rather than interpreted as zero estimates.
    shared = sorted(samples[0]["players"] & samples[1]["players"] & core_player_ids)
    differences = np.array([fits[0][player] - fits[1][player] for player in shared])
    return {
        "stability_players": len(shared),
        "stability_mean_absolute_difference": float(np.mean(np.abs(differences))) if shared else None,
        "stability_rmse": float(np.sqrt(np.mean(differences**2))) if shared else None,
    }


def core_moments(season):
    """Evaluate defender positions only while a core team is on offense."""
    return [
        moment
        for game in season.games
        for event in game.events
        if event.poss_team in CORE_TEAM_IDS
        for moment in event.moments
    ]


def rmse(season, gravity):
    """Core-offense prediction RMSE, with zero for unseen attractors."""
    moments = core_moments(season)
    if not moments:
        raise ValueError("No usable core-team offensive moments in this split.")
    scoring_gravity = {player_id: gravity.get(player_id, 0.0) for player_id in season.player_list}
    squared_error = sum(
        moment.loss(
            scoring_gravity,
            rim_weight=CONFIG.rim_weight,
            decay_power=CONFIG.decay_power,
            eps=CONFIG.eps,
        )
        for moment in moments
    )
    return float(np.sqrt(squared_error / (10 * len(moments))))


def report_coverage(season, gravity):
    """Report unseen players only within the core-team evaluation moments."""
    moments = core_moments(season)
    if not moments:
        raise ValueError("No usable core-team offensive moments in this split.")
    unseen = set()
    unseen_slots = 0
    for moment in moments:
        for player in moment.off_players:
            if player.player_id not in gravity:
                unseen.add(player.player_id)
                unseen_slots += 1
    total_slots = 5 * len(moments)
    print(f"Core-offense evaluation moments: {len(moments)}")
    print(f"Unseen core players: {len(unseen)}; offensive player-moment slots: "
          f"{unseen_slots}/{total_slots} ({unseen_slots / total_slots:.1%})")
    if unseen:
        print(f"Unseen player IDs (zero-gravity fallback): {sorted(unseen)}")


def process_split(label, games):
    print(f"{label} game IDs: {[game['gameid'] for game in games]}", flush=True)
    season = Season(games)
    if season.num_moments == 0:
        raise ValueError(f"{label} has no usable moments.")
    print(f"{label}: {len(games)} games, {season.num_moments} modeled moments", flush=True)
    return season


def save_results(results):
    """Keep each alpha sweep in one timestamped CSV."""
    output_dir = BASE_DIR / "results" / "tune_alpha"
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d_%H%M%S_%f")
    path = output_dir / f"{timestamp}.csv"
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved alpha scores to {path}")
    return path


def main():
    train_games, val_games, test_games = split_games(load_games())
    print(f"Split seed: {SPLIT_SEED}; fixed geometry: {asdict(CONFIG)}")
    train = process_split("Train", train_games)
    val = process_split("Validation", val_games)
    print(f"Reserved test game IDs: {[game['gameid'] for game in test_games]}")

    # Stable player IDs across alpha values, using observed core-team offense.
    core_player_ids = {
        player.player_id
        for moment in core_moments(train)
        for player in moment.off_players
    }
    print("RMSE: core-team offensive moments only; stability: shared core-team players.")
    print("Fits still use all training moments. Stability compares two bootstrap fits.")
    samples = []
    if RUN_STABILITY:
        cached = cache_game_terms(train)
        terms = combine_game_terms(cached, range(len(cached)))["terms"]
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        # Exactly two game samples, fixed across all alpha values.
        for number in range(2):
            indices = rng.choice(len(cached), size=len(cached), replace=True)
            samples.append(combine_game_terms(cached, indices))
            print(f"Bootstrap {number + 1} game IDs: {[train.games[i].id for i in indices]}")
    else:
        terms = normal_terms(train)
    report_coverage(val, dict.fromkeys(train.player_list, 0.0))
    print(f"Validation zero-gravity RMSE: {rmse(val, {}):.4f}")
    header = f"{'Alpha':>12} {'Train RMSE':>14} {'Validation RMSE':>17}"
    if RUN_STABILITY:
        header += f" {'Gravity MAE':>14} {'Gravity RMS diff':>17} {'Players':>9}"
    print(header)
    results = []
    for alpha in ALPHAS:
        gravity = fit_from_terms(terms, train.num_residual_coordinates, alpha)
        train_rmse = rmse(train, gravity)
        val_rmse = rmse(val, gravity)
        stability = stability_scores(samples, alpha, core_player_ids) if RUN_STABILITY else {}
        results.append({
            **asdict(CONFIG),
            "alpha": float(alpha),
            "train_rmse": train_rmse,
            "validation_rmse": val_rmse,
            "split_seed": SPLIT_SEED,
            "core_team_ids": ";".join(str(team_id) for team_id in sorted(CORE_TEAM_IDS)),
            "stability_enabled": RUN_STABILITY,
            "bootstrap_seed": BOOTSTRAP_SEED if RUN_STABILITY else None,
            **stability,
        })
        row = f"{alpha:12.3g} {train_rmse:14.4f} {val_rmse:17.4f}"
        if RUN_STABILITY:
            mae = stability["stability_mean_absolute_difference"]
            rms = stability["stability_rmse"]
            mae_text = f"{mae:.4f}" if mae is not None else "N/A"
            rms_text = f"{rms:.4f}" if rms is not None else "N/A"
            row += f" {mae_text:>14} {rms_text:>17} {stability['stability_players']:9d}"
        print(row, flush=True)

    save_results(results)
    best = min(results, key=lambda result: result["validation_rmse"])
    best_alpha, best_rmse = best["alpha"], best["validation_rmse"]
    print(f"Selected alpha: {best_alpha:.3g}; validation RMSE: {best_rmse:.4f}")
    if best_alpha in (ALPHAS[0], ALPHAS[-1]):
        print("Best alpha is at a grid boundary; consider expanding the grid before testing.")

    if not RUN_FINAL_TEST:
        print("Test evaluation skipped. Enable RUN_FINAL_TEST after settling the experiment.")
        return

    # Refit using the selected normalized alpha, then evaluate test games once.
    # Reprocessing train + validation is deliberate simplicity for this draft.
    development = process_split("Train + validation", train_games + val_games)
    final_config = replace(CONFIG, alpha=best_alpha)
    values, player_ids, _ = development.solve_gravity(final_config)
    final_gravity = dict(zip(player_ids, values))
    test = process_split("Test", test_games)
    report_coverage(test, final_gravity)
    print(f"Test zero-gravity RMSE: {rmse(test, {}):.4f}")
    print(f"Test fitted-gravity RMSE: {rmse(test, final_gravity):.4f}")


if __name__ == "__main__":
    main()
