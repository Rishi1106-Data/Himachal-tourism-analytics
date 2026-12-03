"""
Himachal Tourism Analytics - reusable analysis package.

Modules
-------
config                  Shared paths, schema, and constants.
data_preprocessing      Loading, validation, and cleaning.
feature_engineering     District x Year x Month panel construction.
exploratory_analysis    EDA figures and hypothesis tests.
clustering              K-Means segmentation, validation, PCA view.
hotspot_detection       Demand/safety hotspots and first-pass accident drivers.
driver_analysis         Out-of-district permutation importance, SHAP, and
                        fixed-effects regression for accident drivers.
anomaly_detection       Isolation Forest flagging, stability checks, and
                        second-opinion detectors.
index_sensitivity       Weight-perturbation and PCA checks on the composite indices.
forecasting             Daily-demand forecasting: annual-Fourier SARIMAX,
                        baselines, and rolling-origin cross-validation.
visualization           Shared plot styling and figure-saving helpers.
pipeline                End-to-end orchestration script.
"""

__version__ = "1.0.0"
