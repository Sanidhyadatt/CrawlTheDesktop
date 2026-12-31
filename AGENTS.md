# Spidy Project Rules

These permanent rules apply to all future development in the `spidy` project.

1. **Local-first & privacy by design**: No external network or API calls without explicit configuration (`privacy.allow_external_calls: true`). Default all features to local execution.
2. **EventBus decoupling**: Modules must communicate only via typed async events published and subscribed through `EventBus` (`src/spidy/core/event_bus.py`). Avoid tight direct cross-module coupling.
3. **Interface-first**: Define Abstract Base Classes (ABCs) in `src/spidy/brain/interfaces.py` for `MemoryInterface`, `VisionInterface`, `KnowledgeInterface`, and `LearningInterface` before implementing concrete classes.
4. **Graceful degradation**: Optional dependencies (`CUDA`/`torch`, `EasyOCR`, `Playwright`, `PyAudio`) must be lazily imported and must never crash startup if missing.
5. **Testable everything**: All unit tests must mock OS calls, hardware, and LLM APIs, and pass headlessly with `QT_QPA_PLATFORM=offscreen`.
6. **Permission tiers**: Every skill must declare its permission tier using `PermissionTier` (`src/spidy/skills/permissions.py`):
   - `T0`: Safe read (no side effects)
   - `T1`: One-time confirm
   - `T2`: Always confirm
   - `T3`: Explicit unlock
7. **Regular Git commits & pushes**: After completing every milestone or meaningful change (and verifying tests pass), commit all tracked changes with a clear commit message and push to `origin` (`https://github.com/Sanidhyadatt/CrawlTheDesktop.git`). Never commit `.env`, `.venv/`, or secrets.
