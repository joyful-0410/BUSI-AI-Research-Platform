# Changelog

## v0.5
- Preserved the existing FastAPI prediction, ResNet18, Grad-CAM, lesion-mask comparison and dashboard UI.
- Added structured research documentation: research questions, methodology, results and limitations.
- Added compact aggregate CSV reports for key metrics.
- Reworked README for GitHub visitors and Windows setup.
- Updated Git ignore rules to exclude local datasets, virtual environments and caches.
- Removed bundled Python bytecode cache from the archive.
- Set the Windows launcher default port to 8002 to avoid clashes with older local instances.

## v0.4
- Research performance dashboard and exploratory artifact / OCR pilot summaries.

## v0.6.0
- Research dashboard now dynamically loads aggregate CSV data through FastAPI.
- Added research-data status endpoint.
- Preserved the existing ResNet18 prediction, Grad-CAM and lesion-mask comparison workflow.
- Clarified that aggregate CSVs are not raw per-image records and do not reproduce inferential statistics at runtime.
