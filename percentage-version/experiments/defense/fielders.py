"""Who fielded the ball: attach the outfielder's MLBAM ID to each chance. Self-contained (does not use or change bucket_model).

Statcast lists the fielders on every ball in play (fielder_7, fielder_8, fielder_9 are the left, center and right fielder) and
hit_location says which position fielded it. A chance gets an ID only when the ball was fielded by an outfielder (hit_location
7, 8 or 9); the chances file has no at-bat number, so each chance is matched to its Statcast play on MATCH, and a match that
points at two different fielders is left blank."""
import numpy as np
import pandas as pd

MATCH = ["gid", "inning", "outs_pre", "event", "sc_launch_speed", "sc_launch_angle"]
OUTFIELD = {7: "fielder_7", 8: "fielder_8", 9: "fielder_9"}
POSITIONS = {7: "LF", 8: "CF", 9: "RF"}


def outfielder_of(hit_location, fielders):
    """The ID of the outfielder who fielded the ball, or NaN. fielders is a DataFrame with fielder_7/8/9 columns."""
    out = np.full(len(hit_location), np.nan)
    for position, column in OUTFIELD.items():
        out = np.where(hit_location.to_numpy() == position, fielders[column].to_numpy(dtype=float), out)
    return pd.Series(out, index=hit_location.index)


def lookup_for_season(raw_statcast, plays_statcast):
    """One season's MATCH -> fielder_id and position (LF/CF/RF) table. raw_statcast has game_pk, at_bat_number, type, hit_location, fielder_7/8/9;
    plays_statcast has MATCH plus game_pk, at_bat_number."""
    in_play = raw_statcast[raw_statcast["type"] == "X"].drop(columns="type")
    joined = plays_statcast[[*MATCH, "game_pk", "at_bat_number"]].merge(in_play, on=["game_pk", "at_bat_number"])
    location = pd.to_numeric(joined["hit_location"], errors="coerce")
    joined["fielder_id"] = outfielder_of(location, joined)
    joined["position"] = location.map(POSITIONS).where(joined["fielder_id"].notna())
    return joined[[*MATCH, "fielder_id", "position"]]


def attach_outfielder(chances, lookups):
    """chances with a fielder_id column (NaN when not an outfield ball or the match is ambiguous). lookups = list of
    lookup_for_season tables."""
    lookup = pd.concat(lookups)
    lookup = lookup.astype({"sc_launch_speed": float, "sc_launch_angle": float, "inning": int, "outs_pre": int})
    # the same key pointing at two different answers (including "outfielder" vs "not") is left blank
    answers = lookup.groupby(MATCH, dropna=False)["fielder_id"].transform(lambda s: s.nunique(dropna=False))
    positions = lookup.groupby(MATCH, dropna=False)["position"].transform(lambda s: s.nunique(dropna=False))
    lookup.loc[(answers > 1) | (positions > 1), ["fielder_id", "position"]] = np.nan
    return chances.merge(lookup.drop_duplicates(MATCH), on=MATCH, how="left", validate="many_to_one")
