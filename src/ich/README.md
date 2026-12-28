# Source package layout

The package directories below define the intended home for reusable code. The
current root-level modules are deliberately not moved in this pass because
research scripts import them by their existing names (for example, `from prep
import ...`) and use repository-root-relative data paths.

Planned modules:
- `data/`: dataset manifests and loading helpers.
- `preprocessing/`: reusable preprocessing and mask utilities.
- `models/`: model definitions and inference helpers.
- `metrics/`: metric implementations with explicit aggregation units.

Move code here only in a dedicated compatibility change that updates imports
without changing algorithm behavior or recorded results.
