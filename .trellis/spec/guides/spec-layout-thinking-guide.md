# Spec Layout Thinking Guide

> **Purpose**: Avoid the most common Trellis spec initialization mistakes — putting files in the wrong directory level so they don't register as a layer.

---

## The Rule (monorepo)

When `config.yaml` declares `packages:`, Trellis treats the project as a monorepo and **scans `<package>/<layer>/` subdirectories** for spec layers:

```
.trellis/spec/
├── <package>/            ← declared in config.yaml
│   ├── index.md          ← package entry
│   └── <layer>/          ← each layer MUST be a subdirectory
│       └── index.md
├── <other-package>/
│   └── <layer>/
│       └── index.md
└── guides/               ← shared across all packages
    └── *.md
```

`_scan_spec_layers()` in `.trellis/scripts/common/packages_context.py:30-36` literally does `spec_dir / package` and then lists immediate subdirectories. **Files at the package root do not register.**

---

## When to Think About Spec Layout

- [ ] You just ran `trellis init` and the spec dir got populated with template files
- [ ] You're about to add or move a spec file
- [ ] `python3 .trellis/scripts/get_context.py --mode packages` shows `Spec: not configured` for your package
- [ ] You deleted a template package and replaced it with a real one
- [ ] You're consolidating multiple single-file specs into a layer

---

## Common Mistakes

### Mistake 1: Flat layout (files directly under package/)

```
.trellis/spec/consumers/
├── index.md
├── script-conventions.md      ← ❌ NOT a layer, won't register
└── tracks-io.md               ← ❌ NOT a layer
```

**Symptom**: `get_context.py --mode packages` shows:
```
### consumers
Path: courtstate/consumers
Spec: not configured
```

**Fix**: Move each file into its own subdirectory:
```
.trellis/spec/consumers/
├── index.md
├── scripts/
│   └── index.md
└── tracks-io/
    └── index.md
```

**Verified working output**:
```
### consumers
Path: courtstate/consumers
Spec layers: scripts, tracks-io
```

### Mistake 2: Empty `__init__.py` in spec layer

Some web search results suggest creating `__init__.py` in spec layers to make Python "see" them. **Wrong for Trellis** — spec directories are scanned by Trellis's own filesystem code, not Python's import system. Skip `__init__.py` entirely in `.trellis/spec/`.

### Mistake 3: Skipping the package declaration

If you create `.trellis/spec/consumers/` without adding `packages:` to `config.yaml`, the file still exists but won't be linked to a package.

**Symptom**: `get_context.py --mode packages` returns `Single-repo project (no packages configured)`.

**Fix**: Declare it in `config.yaml`:
```yaml
packages:
  consumers:
    path: courtstate/consumers
```

### Mistake 4: Path mismatch between code and spec

If `packages.consumers.path = courtstate/consumers` but the actual code is in `src/consumers/`, Trellis gets confused. Path must match exactly.

---

## Verification Command

After any spec layout change:

```bash
python3 .trellis/scripts/get_context.py --mode packages
```

Expected output:
```
## PACKAGES

### <your-package>
Path: <code path>
Spec layers: <layer1>, <layer2>, ...

### Shared Guides (always included)
Path: .trellis/spec/guides/index.md
```

If you see `Spec: not configured` or empty `Spec layers:` — go back to the Common Mistakes section.

---

## When Single-Repo Mode Is Right

If your project has **no package concept at all** (one Python module, one app), you can skip the `packages:` block entirely. Trellis then scans `.trellis/spec/<layer>/` directly (one level deep). The `trellis init` template default assumes monorepo — strip the `packages:` block if you're single-repo.

---

## Reference

- Trellis source: `.trellis/scripts/common/packages_context.py:30-36` (`_scan_spec_layers`)
- Layer rules: `.trellis/spec/guides/cross-layer-thinking-guide.md`
- Init workflow: `.trellis/spec/guides/index.md` (this file is registered as a shared guide)