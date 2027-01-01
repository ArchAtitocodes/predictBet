"""
PredictBet AI — Unified Core Modeling, De-Vigging & Heatmap Module
==================================================================

Single canonical import surface for modeling, de-vigging, market comparison,
GLM fitting, ensemble blending, and scoreline heatmap generation. Used by:
  - ``streamlit_app.py``
  - ``backend/server.py``
  - ``backend/pipeline.py``
  - ``backend/analytics.py``

Re-exporting from this module eliminates divergent imports across the dual
Streamlit / FastAPI paths while keeping full backwards compatibility with
existing modules and tests.
"""
from __future__ import annotations

if __package__:
    from .analytics import (
        _blend_estimator_goals,
        fit_poisson_glm_ratings,
        fit_sklearn_poisson_ratings,
        fit_statsmodels_glm_ratings,
        generate_scoreline_heatmap,
        update_model_probabilities,
    )
    from .deep_scraper import (
        MatchModelResult,
        TeamForm,
        build_model,
        compare_to_market,
        devig_1x2,
        devig_shin_1x2,
        dixon_coles_tau,
        poisson_pmf,
        weighted_shrunk_rate,
    )
    from .intelligence import (
        EnsembleResult,
        EstimatorOutput,
        build_ensemble,
    )
else:
    from analytics import (
        _blend_estimator_goals,
        fit_poisson_glm_ratings,
        fit_sklearn_poisson_ratings,
        fit_statsmodels_glm_ratings,
        generate_scoreline_heatmap,
        update_model_probabilities,
    )
    from deep_scraper import (
        MatchModelResult,
        TeamForm,
        build_model,
        compare_to_market,
        devig_1x2,
        devig_shin_1x2,
        dixon_coles_tau,
        poisson_pmf,
        weighted_shrunk_rate,
    )
    from intelligence import (
        EnsembleResult,
        EstimatorOutput,
        build_ensemble,
    )

__all__ = [
    # Data types
    "MatchModelResult",
    "TeamForm",
    "EnsembleResult",
    "EstimatorOutput",
    # Core math & Dixon-Coles
    "poisson_pmf",
    "weighted_shrunk_rate",
    "dixon_coles_tau",
    # De-vigging & market comparison
    "devig_1x2",
    "devig_shin_1x2",
    "compare_to_market",
    # Model building & GLM fitting
    "build_model",
    "fit_poisson_glm_ratings",
    "fit_statsmodels_glm_ratings",
    "fit_sklearn_poisson_ratings",
    "_blend_estimator_goals",
    "update_model_probabilities",
    "build_ensemble",
    # Visualization
    "generate_scoreline_heatmap",
]
