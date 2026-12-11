# MediCrop – User-Centered Design (UCD) & Responsive UX Report

## 1. Existing Usability Problems Audited
Inspection of the original `frontend/first.html`, `frontend/second.html`, and `frontend/last.html` identified the following concrete issues:
1. **Mobile Horizontal Overflow & Cramped Bottom Bar:** `first.html` used `gap-16` (64px) between 4 bottom navigation buttons plus `px-8` padding, exceeding `320px`–`360px` mobile viewports.
2. **Hero Clipping & Below-the-Fold Primary CTA:** A `50vh`–`60vh` hero banner with `-mt-16` negative overlap pushed the **Start Analysis** button below the fold on mobile devices.
3. **Cramped Statistics & Inaccurate Claims:** A 3-column horizontal flex row with vertical dividers broke at narrow widths and previously showed unverified claims (`98% Accuracy`, `2s Scan Time`, `50+ Crops`) and inaccurate copy (*"analyze soil health"*).
4. **Non-Functional Navigation & Missing Accessibility:** Bottom nav `History`, `About`, and `Profile` buttons had no `onclick` handlers; the mobile drawer lacked `aria-expanded`, `aria-controls`, `role="dialog"`, `Escape` key support, skip links, `:focus-visible` outlines, and `prefers-reduced-motion`.
5. **Grid Item Overflow Risk:** Missing `min-width: 0` on CSS Grid children could allow wide badges/content to push grid tracks beyond narrow mobile viewports.

---

## 2. Provisional User Personas & Requirements *(Design Assumptions)*
> *Note: No formal user interviews were conducted; the personas below are provisional UCD assumptions.*

| Persona | Device Context | Primary Goal | Key Requirement |
| :--- | :--- | :--- | :--- |
| **Farmer / Grower** | Smartphone (`320px`–`430px`), variable network | Capture a leaf photo and get screening guidance fast | Above-the-fold **Start Analysis** CTA, clear instructions, ≥44px touch targets |
| **First-Time Visitor** | Mobile or Tablet (`360px`–`768px`) | Understand what MediCrop does and how to use it | Clear 3-step explanation, plain terminology, no jargon |
| **Technical Evaluator** | Laptop / Desktop (`1024px`–`1920px`) | Inspect architecture, verified metrics, and limitations | Transparent **About Our Model** section with real validation & epoch data |

---

## 3. Key User Journey
`Open MediCrop (index.html -> first.html)` → `Understand screening purpose & click Start Analysis` → `Upload or capture leaf image (second.html)` → `Browser TensorFlow.js inference` → `View Model Confidence, uncertainty notice, and care steps (last.html)`

---

## 4. Design Decisions & Responsive System
- **Mobile-First Design System ([`frontend/styles.css`](frontend/styles.css)):**
  - CSS custom properties (`--mc-bg`, `--mc-primary`, `--mc-accent`, `--mc-text`, `--mc-max-width: 1280px`).
  - Fluid typography via `clamp()` (`.mc-hero-title`, `.mc-section-title`, `.mc-lead`).
  - `min-width: 0` on all `.mc-container > *`, `.grid > *`, `.mc-stats-grid > *`, `.mc-steps-grid > *` to prevent narrow-viewport grid blowout.
- **Responsive Breakpoints:**
  - **Mobile (`320px`–`479px`):** Sticky header with MediCrop logo + 44×44px hamburger button, single-column hero with full-width **Start Analysis** CTA above the fold, vertically stacked 1-column stats, 1-column "How MediCrop Works" cards.
  - **Large Mobile / Small Tablet (`480px`–`767px`):** 3-column stats grid inside the preview card.
  - **Tablet (`768px`–`1023px`):** Horizontal top navigation bar (`How It Works`, `About Model`, `History`, `Profile`, `Analyze Leaf`), 3-column "How MediCrop Works" grid, 2-column "About Our Model" cards.
  - **Laptop / Desktop / Wide (`1024px`, `1280px`, `1440px`, `1920px`):** 12-column split hero (`lg:col-span-7` copy + CTA, `lg:col-span-5` preview + verified metrics) centered within `max-width: 1280px`.

---

## 5. Accessibility Improvements (WCAG 2.2 AA)
- Semantic landmarks: `<header>`, `<nav aria-label="...">`, `<main id="main-content">`, `<section>`, `<article>`, `<footer>`.
- Skip-to-content link (`.skip-link`) and visible `:focus-visible` outlines (`2px solid #00d4aa`).
- Accessible mobile drawer (`role="dialog"`, `aria-modal="true"`, `aria-expanded`, `aria-controls="sidebar"`, `Escape` key closes drawer and modals).
- Minimum `44px × 44px` touch targets (`.touch-target`) on navigation links, buttons, and modal close controls.
- `@media (prefers-reduced-motion: reduce)` disables transitions and animations.
- Descriptive `alt` text on sample leaf image and `aria-hidden="true"` on decorative icons.

---

## 6. Before-and-After Comparison
| Aspect | Before | After |
| :--- | :--- | :--- |
| **Mobile Primary CTA** | Pushed below `50vh` hero + negative margin | Immediately visible above the fold, full-width on mobile |
| **Navigation** | Non-functional bottom bar (`gap-16` overflow) | Sticky responsive header + accessible mobile drawer; working History/Profile modals |
| **Statistics** | `98% Accuracy`, `2s Scan Time`, `50+ Crops` | `42.0% Validation Accuracy`, `72 Epochs Completed`, `38 Supported Classes` |
| **Model Transparency** | Minimal inline details | Dedicated **About Our Model** section with dataset split, Top-5 (`78.10%`), and limitations |

---

## 7. Testing Performed & Remaining Manual QA
- **Performed:**
  - Headless Google Chrome visual rendering & screenshots of `first.html` at `768×1024` (tablet), `1280×800` (desktop), and `1920×1080` (wide desktop): verified balanced spacing, readable typography, zero overlap, and prominent CTA.
  - Linked `styles.css` in `second.html` and `last.html` for consistent `:focus-visible`, `overflow-x: clip`, and reduced-motion support.
  - Verified `git diff --check` and JavaScript syntax (`node --check`).
- **Limitation of Automated Headless Test:**
  - On macOS, headless Chrome enforces a minimum Cocoa window width (~500px), so `--window-size=320,700` screenshots crop a ~500px render rather than emulating a true `320px` mobile viewport.
  - Interactive Chrome DevTools mobile device emulation (`320px`, `360px`, `390px`, `430px`) and live touch/upload testing should be performed manually in Chrome DevTools Device Toolbar after Render deploys.
