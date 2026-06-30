from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/change_points_matplotlib")

import numpy as np
import pandas as pd
from arch import arch_model


@dataclass(frozen=True)
class GARCHSpecification:
    vol: str = "GARCH"
    p: int | list[int] = 1
    o: int = 0
    q: int = 1
    dist: str = "normal"
    mean: str = "Zero"

    @property
    def name(self) -> str:
        return f"{self._volatility_name()}({self._order_name()}) {self._distribution_name()}"

    def arch_kwargs(self) -> dict:
        vol = self.vol.upper()
        kwargs = {"vol": vol, "p": self.p, "dist": self.dist, "mean": self.mean}
        if vol in {"GARCH", "EGARCH", "APARCH"}:
            kwargs.update({"o": self.o, "q": self.q})
        elif vol == "FIGARCH":
            kwargs.update({"q": self.q})
        return kwargs

    def _volatility_name(self) -> str:
        return self.vol.upper()

    def _order_name(self) -> str:
        vol = self.vol.upper()
        if isinstance(self.p, list):
            p_label = ",".join(str(value) for value in self.p)
            p_label = f"[{p_label}]"
        else:
            p_label = str(self.p)

        if vol in {"ARCH", "HARCH"}:
            return p_label
        if vol == "FIGARCH":
            return f"{p_label},{self.q}"
        return f"{p_label},{self.o},{self.q}"

    def _distribution_name(self) -> str:
        names = {
            "normal": "Gaussian",
            "gaussian": "Gaussian",
            "t": "Student-t",
            "studentst": "Student-t",
            "skewt": "Skewed Student-t",
            "skewstudent": "Skewed Student-t",
            "ged": "GED",
            "generalized error": "GED",
        }
        return names.get(self.dist.lower(), self.dist)


class GARCHSelector:
    def __init__(
        self,
        series,
        specs: Optional[Sequence[GARCHSpecification | dict]] = None,
        volatilities: Iterable[str] = ("ARCH", "GARCH", "EGARCH", "FIGARCH", "APARCH", "HARCH"),
        p_orders: Iterable[int] = (1, 5),
        o_orders: Iterable[int] = (0, 1),
        q_orders: Iterable[int] = (1, 5),
        distributions: Iterable[str] = ("normal", "t", "skewt"),
        mean: str = "Zero",
        rescale: bool | None = False,
    ):
        self.series = self._prepare_series(series)
        self.specs = self._build_specs(specs, volatilities, p_orders, o_orders, q_orders, distributions, mean)
        self.rescale = rescale
        self.results = []
        self.summary_table: Optional[pd.DataFrame] = None

    def fit(self) -> "GARCHSelector":
        rows = []
        self.results = []

        for spec in self.specs:
            row = {
                "specification": spec.name,
                "vol": spec.vol,
                "p": spec.p,
                "o": spec.o,
                "q": spec.q,
                "distribution": spec._distribution_name(),
                "mean": spec.mean,
                "aic": np.nan,
                "bic": np.nan,
                "loglikelihood": np.nan,
                "nobs": len(self.series),
                "status": "failed",
                "error": "",
            }
            try:
                model = arch_model(self.series, rescale=self.rescale, **spec.arch_kwargs())
                fit_result = model.fit(disp="off")
                row.update(
                    {
                        "aic": fit_result.aic,
                        "bic": fit_result.bic,
                        "loglikelihood": fit_result.loglikelihood,
                        "nobs": fit_result.nobs,
                        "status": "ok",
                    }
                )
                self.results.append({"spec": spec, "result": fit_result, "row": row})
            except Exception as exc:
                row["error"] = str(exc)
                self.results.append({"spec": spec, "result": None, "row": row})

            rows.append(row)

        self.summary_table = pd.DataFrame(rows).sort_values(["status", "aic", "bic"], na_position="last")
        return self

    def summary(self) -> pd.DataFrame:
        if self.summary_table is None:
            raise ValueError("fit the selector before calling summary")

        table = self.summary_table.copy()
        display_columns = ["specification", "aic", "bic", "loglikelihood", "nobs", "status"]
        print(table[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

        fitted = table[table["status"] == "ok"]
        if fitted.empty:
            print("\nNo specifications were fitted successfully.")
            return table

        best_aic = fitted.loc[fitted["aic"].idxmin()]
        best_bic = fitted.loc[fitted["bic"].idxmin()]
        print("\nBest by AIC:")
        print(f"  {best_aic['specification']} | AIC={best_aic['aic']:.4f} | BIC={best_aic['bic']:.4f}")
        print("Best by BIC:")
        print(f"  {best_bic['specification']} | AIC={best_bic['aic']:.4f} | BIC={best_bic['bic']:.4f}")

        failed = table[table["status"] != "ok"]
        if not failed.empty:
            print(f"\nFailed specifications: {len(failed)}")

        return table

    @staticmethod
    def _prepare_series(series) -> pd.Series:
        prepared = pd.Series(series, dtype="float64").replace([np.inf, -np.inf], np.nan).dropna()
        if prepared.ndim != 1:
            raise ValueError("series must be one-dimensional")
        if len(prepared) < 20:
            raise ValueError("series must contain at least 20 finite observations")
        return prepared

    @staticmethod
    def _build_specs(
        specs: Optional[Sequence[GARCHSpecification | dict]],
        volatilities: Iterable[str],
        p_orders: Iterable[int],
        o_orders: Iterable[int],
        q_orders: Iterable[int],
        distributions: Iterable[str],
        mean: str,
    ) -> list[GARCHSpecification]:
        if specs is not None:
            built_specs = [
                spec if isinstance(spec, GARCHSpecification) else GARCHSpecification(**spec)
                for spec in specs
            ]
        else:
            built_specs = []
            for vol in volatilities:
                vol_name = vol.upper()
                if vol_name in {"ARCH", "HARCH"}:
                    built_specs.extend(
                        GARCHSpecification(vol=vol_name, p=p, o=0, q=0, dist=dist, mean=mean)
                        for p in p_orders
                        for dist in distributions
                    )
                elif vol_name == "FIGARCH":
                    built_specs.extend(
                        GARCHSpecification(vol=vol_name, p=p, o=0, q=q, dist=dist, mean=mean)
                        for p in p_orders
                        for q in q_orders
                        for dist in distributions
                    )
                elif vol_name in {"GARCH", "EGARCH", "APARCH"}:
                    built_specs.extend(
                        GARCHSpecification(vol=vol_name, p=p, o=o, q=q, dist=dist, mean=mean)
                        for p in p_orders
                        for o in o_orders
                        for q in q_orders
                        for dist in distributions
                    )
                else:
                    raise ValueError(f"Unsupported volatility specification: {vol}")

        if not built_specs:
            raise ValueError("at least one GARCH specification is required")
        return built_specs
