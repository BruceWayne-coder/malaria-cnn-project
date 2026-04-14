# Assumptions

1. The project is locked to the NIH/NLM malaria `cell_images` dataset as the primary dataset for all core experiments.
2. The first version should run on Windows with PowerShell, because that matches the current environment.
3. The user may not have a GPU, so CPU-compatible defaults are important.
4. The final project will include both a lightweight baseline and a stronger transfer learning model.
5. Streamlit is the preferred deployment option because it is simple to demo in a classroom or viva.
6. The dataset is nearly balanced, but imbalance-handling will still be implemented because it is a rubric requirement and good engineering practice.
7. The initial phase focuses on data readiness, project organization, and reproducibility before full model training.
8. Any secondary dataset, if used later, will only be for optional external validation and not as the main training source.
