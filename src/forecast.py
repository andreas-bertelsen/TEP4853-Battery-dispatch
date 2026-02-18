from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


try:
	import lightgbm as lgb

	_HAS_LIGHTGBM = True
except Exception:
	lgb = None
	_HAS_LIGHTGBM = False


@dataclass
class ForecastConfig:
	lags_hours: Tuple[int, ...] = (1, 2, 3, 6, 12, 24, 36, 48, 72, 168, 336)
	windows: Tuple[int, ...] = (24, 48, 168)
	spike_k: float = 3.0
	max_missing_ratio: float = 0.1
	val_window_hours: int = 24 * 28
	min_train_samples: int = 24 * 60
	ew_halflife_hours: float = 24.0


def _ensure_tz_index(index: pd.DatetimeIndex, default_tz: str) -> pd.DatetimeIndex:
	if index.tz is None:
		return index.tz_localize(default_tz)
	return index


def _clean_and_align_prices(
	prices: pd.Series,
	default_tz: str,
) -> pd.DataFrame:
	if not isinstance(prices.index, pd.DatetimeIndex):
		raise ValueError("prices must have a DatetimeIndex")

	index = _ensure_tz_index(prices.index, default_tz)
	series = pd.Series(prices.values, index=index, name="price").sort_index()
	series = series.groupby(level=0).last()

	full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
	full_index = _ensure_tz_index(full_index, default_tz)

	df = series.reindex(full_index).to_frame()
	was_missing = df["price"].isna()

	# Impute missing values: prefer same hour previous day, else forward fill.
	filled = df["price"].copy()
	filled = filled.where(~was_missing, filled.shift(24))
	filled = filled.ffill()

	df["price"] = filled
	df["was_missing"] = was_missing
	df["imputed"] = was_missing & df["price"].notna()

	return df


def _calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
	hour = index.hour
	dow = index.dayofweek
	month = index.month

	data = {
		"hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
		"hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
		"dow_sin": np.sin(2.0 * np.pi * dow / 7.0),
		"dow_cos": np.cos(2.0 * np.pi * dow / 7.0),
		"month_sin": np.sin(2.0 * np.pi * month / 12.0),
		"month_cos": np.cos(2.0 * np.pi * month / 12.0),
	}
	return pd.DataFrame(data, index=index)


def _build_feature_frame(
	price_df: pd.DataFrame,
	config: ForecastConfig,
	clip_bounds: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
	price = price_df["price"]
	features = _calendar_features(price.index)

	for lag in config.lags_hours:
		features[f"lag_{lag}"] = price.shift(lag)

	for window in config.windows:
		shifted = price.shift(1).rolling(window)
		features[f"roll_mean_{window}"] = shifted.mean()
		features[f"roll_std_{window}"] = shifted.std()
		features[f"roll_min_{window}"] = shifted.min()
		features[f"roll_max_{window}"] = shifted.max()

	ew = price.shift(1).ewm(halflife=config.ew_halflife_hours, adjust=False)
	features["ewm_mean_24"] = ew.mean()
	features["ewm_std_24"] = ew.std()

	features["abs_change_1"] = (price.shift(1) - price.shift(2)).abs()

	roll_mean_168 = price.shift(1).rolling(168).mean()
	roll_std_168 = price.shift(1).rolling(168).std()
	threshold = roll_mean_168 + config.spike_k * roll_std_168
	features["spike_flag"] = (price.shift(1) > threshold).astype(float)

	if clip_bounds is not None:
		lower, upper = clip_bounds
		features["lag_1_clip"] = price.shift(1).clip(lower, upper)

	if "imputed" in price_df.columns:
		features["imputed_flag"] = price_df["imputed"].astype(float)
	else:
		features["imputed_flag"] = 0.0

	frame = features.copy()
	frame["price"] = price
	return frame


def _train_model(
	X_train: pd.DataFrame,
	y_train: pd.Series,
	X_val: Optional[pd.DataFrame],
	y_val: Optional[pd.Series],
) -> object:
	if _HAS_LIGHTGBM:
		params: Dict[str, object] = {
			"objective": "regression",
			"learning_rate": 0.05,
			"num_leaves": 63,
			"min_child_samples": 100,
			"colsample_bytree": 0.8,
			"subsample": 0.8,
			"subsample_freq": 1,
			"n_estimators": 2000,
			"random_state": 42,
		}
		model = lgb.LGBMRegressor(**params)
		if X_val is not None and y_val is not None:
			model.fit(
				X_train,
				y_train,
				eval_set=[(X_val, y_val)],
				eval_metric="mae",
				callbacks=[lgb.early_stopping(50, verbose=False)],
			)
		else:
			model.fit(X_train, y_train)
		return model

	model = HistGradientBoostingRegressor(
		loss="squared_error",
		learning_rate=0.05,
		max_depth=8,
		max_iter=400,
		min_samples_leaf=50,
		random_state=42,
	)
	model.fit(X_train, y_train)
	return model


def _rolling_origin_metrics(
	feature_frame: pd.DataFrame,
	feature_cols: List[str],
	config: ForecastConfig,
	debug: bool,
) -> None:
	if not debug:
		return

	df = feature_frame.dropna()
	if len(df) < config.min_train_samples + config.val_window_hours:
		print("[forecast] not enough data for rolling-origin evaluation")
		return

	n_splits = 3
	total = len(df)
	val = config.val_window_hours
	step = val
	start = total - (n_splits * step)
	if start < config.min_train_samples:
		start = config.min_train_samples

	for split in range(n_splits):
		val_start = start + split * step
		val_end = val_start + val
		train = df.iloc[:val_start]
		val_df = df.iloc[val_start:val_end]

		if len(train) < config.min_train_samples or len(val_df) == 0:
			continue

		model = _train_model(train[feature_cols], train["price"], None, None)
		preds = model.predict(val_df[feature_cols])
		mae = mean_absolute_error(val_df["price"], preds)
		rmse = mean_squared_error(val_df["price"], preds, squared=False)

		naive_24 = val_df["lag_24"]
		naive_168 = val_df.get("lag_168")
		base = []
		if naive_24 is not None:
			base.append(("naive_24", mean_absolute_error(val_df["price"], naive_24)))
		if naive_168 is not None:
			base.append(("naive_168", mean_absolute_error(val_df["price"], naive_168)))

		baseline_txt = ", ".join([f"{name}={value:.2f}" for name, value in base])
		print(
			f"[forecast] split {split + 1}: MAE={mae:.2f}, RMSE={rmse:.2f}, {baseline_txt}"
		)


def _predict_recursive(
	model: object,
	history_prices: pd.Series,
	start_ts: pd.Timestamp,
	horizon_hours: int,
	clip_bounds: Optional[Tuple[float, float]],
	feature_cols: List[str],
	config: ForecastConfig,
) -> pd.Series:
	future_index = pd.date_range(start_ts, periods=horizon_hours, freq="h")
	future_index = _ensure_tz_index(future_index, start_ts.tzinfo or "UTC")

	preds: List[float] = []
	history = history_prices.copy()

	for ts in future_index:
		extended = pd.concat([history, pd.Series([np.nan], index=[ts])])
		frame = _build_feature_frame(
			extended.to_frame("price"),
			config,
			clip_bounds=clip_bounds,
		)
		row = frame.loc[ts, feature_cols]
		if row.isna().any():
			raise ValueError("Insufficient history to build features for forecast")

		yhat = float(model.predict(pd.DataFrame([row]))[0])
		preds.append(yhat)
		history.loc[ts] = yhat

	return pd.Series(preds, index=future_index, name="forecast")


def forecast_horizon(
	prices: pd.Series,
	target_ts: pd.Timestamp,
	horizon_hours: int = 72,
	lookback_days: int = 180,
	window_hours: int = 720,
	debug: bool = False,
	config: Optional[ForecastConfig] = None,
) -> pd.Series:
	config = config or ForecastConfig()

	if target_ts.tzinfo is None:
		if isinstance(prices.index, pd.DatetimeIndex) and prices.index.tz is not None:
			target_ts = target_ts.tz_localize(prices.index.tz)
		else:
			target_ts = target_ts.tz_localize("UTC")

	cleaned = _clean_and_align_prices(prices, default_tz=str(target_ts.tzinfo))

	history_end = target_ts - pd.Timedelta(hours=1)
	history_start = target_ts - pd.Timedelta(days=lookback_days)
	history = cleaned.loc[history_start:history_end]
	if history.empty:
		raise ValueError("No historical data available for the requested window")

	missing_ratio = history["was_missing"].mean()
	if missing_ratio > config.max_missing_ratio:
		coverage = 1.0 - float(missing_ratio)
		raise ValueError(
			f"Too many missing hours in training window: coverage={coverage:.2%}"
		)
	if debug:
		imputed_ratio = history["imputed"].mean()
		print(
			f"[forecast] history hours={len(history)}, "
			f"missing={missing_ratio:.2%}, imputed={imputed_ratio:.2%}"
		)

	train_end = history_end
	train_start = max(
		history_start, train_end - pd.Timedelta(hours=window_hours - 1)
	)
	train_prices = cleaned.loc[train_start:train_end, "price"]
	if train_prices.empty:
		raise ValueError("Training window is empty after alignment")

	clip_bounds = (
		float(train_prices.quantile(0.005)),
		float(train_prices.quantile(0.995)),
	)

	frame = _build_feature_frame(
		cleaned.loc[:train_end],
		config,
		clip_bounds=clip_bounds,
	)
	frame = frame.loc[train_start:train_end].dropna()
	if len(frame) < config.min_train_samples:
		hard_floor = 24 * 7
		if len(frame) < hard_floor:
			raise ValueError("Not enough samples after feature generation")
		if debug:
			print(
				"[forecast] fewer samples than min_train_samples; "
				"training with available data"
			)

	feature_cols = [c for c in frame.columns if c != "price"]

	_rolling_origin_metrics(frame, feature_cols, config, debug)

	X_val = None
	y_val = None
	if len(frame) > config.min_train_samples + config.val_window_hours:
		val_start = -config.val_window_hours
		train_df = frame.iloc[:val_start]
		val_df = frame.iloc[val_start:]
		X_train = train_df[feature_cols]
		y_train = train_df["price"]
		X_val = val_df[feature_cols]
		y_val = val_df["price"]
	else:
		X_train = frame[feature_cols]
		y_train = frame["price"]

	model = _train_model(X_train, y_train, X_val, y_val)

	history_prices = cleaned.loc[:history_end, "price"]
	forecast = _predict_recursive(
		model,
		history_prices,
		target_ts,
		horizon_hours,
		clip_bounds,
		feature_cols,
		config,
	)

	return forecast
