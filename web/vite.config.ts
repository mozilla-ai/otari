import { fileURLToPath } from "node:url"
import babel from "@rolldown/plugin-babel"
import tailwindcss from "@tailwindcss/vite"
import { tanstackRouter } from "@tanstack/router-plugin/vite"
import react, { reactCompilerPreset } from "@vitejs/plugin-react"
import { defineConfig } from "vitest/config"
import { pwaManifest } from "./pwaManifest.ts"
import { settingsIndex } from "./settingsIndex.ts"

// The dashboard is served by the gateway at "/", so we build straight into the
// Python package (src/gateway/static/dashboard). The output is gitignored, not
// committed: Vite content-hashes every asset filename, so a committed bundle made
// any two branches touching web/src conflict by construction. The Docker image
// builds it in a Node stage instead. See AGENTS.md ("Web dashboard").
const outDir = fileURLToPath(
  new URL("../src/gateway/static/dashboard", import.meta.url),
)

// The dev server reads files from web/ only. Widening server.fs.allow to the
// repo root would serve gitignored secrets (config.yml, otari.db) at /@fs/...
const webRoot = fileURLToPath(new URL("./", import.meta.url))

// The gateway serves the dashboard and the API from one origin, so the app
// fetches "/api/v1/..." as same-origin paths. `pnpm run dev` serves
// only the SPA, so proxy those to a running gateway. Override the target to
// develop against a deployed gateway instead of a local one:
//   OTARI_DEV_API=https://otari.example.com pnpm run dev
const apiTarget = process.env.OTARI_DEV_API ?? "http://localhost:8000"
const apiProxy = { target: apiTarget, changeOrigin: true }

// Which gateway the dev server talks to decides which master key signs you in,
// and the app reports an unreachable or unauthorized gateway as an invalid key.
// Print the target so it is obvious which one is in play.
const announceApiTarget = {
  name: "announce-api-target",
  apply: "serve",
  configureServer(server: {
    httpServer: { once: (e: string, cb: () => void) => void } | null
  }) {
    server.httpServer?.once("listening", () => {
      const origin = process.env.OTARI_DEV_API ? "OTARI_DEV_API" : "default"
      console.log(`\n  ➜  API:     ${apiTarget}  (${origin})\n`)
    })
  },
} as const

// Node 26 renamed the flag to `--webstorage` and takes `--no-webstorage`; 22 and
// 24 know only the experimental spelling and abort on the new one. CI runs the
// LTS and the images build on 26, so the suite has to start under both.
const webStorageOptOut =
  Number(process.versions.node.split(".")[0]) >= 26
    ? "--no-webstorage"
    : "--no-experimental-webstorage"

export default defineConfig({
  base: "/",
  plugins: [
    // Generates src/routeTree.gen.ts from src/routes/, and splits each route's
    // component into its own chunk (autoCodeSplitting), which is why a route
    // file may export nothing but `Route`. Must precede the React plugin: it
    // rewrites the route modules that plugin then compiles.
    tanstackRouter({ target: "react", autoCodeSplitting: true }),
    react(),
    // The React Compiler memoizes components and derived values at build time,
    // which is why the frontend standards say not to sprinkle useMemo/useCallback
    // by hand. It is a Babel pass, and as of @vitejs/plugin-react 6 that plugin no
    // longer hosts one: the pass runs as its own plugin here, configured by the
    // `reactCompilerPreset` helper that plugin still exports (a preset over
    // babel-plugin-react-compiler with the include/exclude filter already set, so
    // node_modules stays out of it, as the old `include` default did).
    //
    // Deliberately Babel and not `react({ compiler: true })`, the plugin's other
    // route: that one swaps in oxc-transform-react, a Rust reimplementation the
    // plugin still labels experimental, so it would change which compiler decides
    // what to memoize. otari-ai/frontend runs the Babel pass; keep the two
    // configured alike. React 19 is the preset's default target.
    babel({ presets: [reactCompilerPreset()] }),
    tailwindcss(),
    // The web app manifest, generated from the resolved `base` because a
    // static file in public/ is copied verbatim and pointed installs back at
    // the origin root when the bundle was built under a base path (#857).
    pwaManifest(),
    settingsIndex({
      routeDirectories: [
        fileURLToPath(new URL("./src/routes", import.meta.url)),
      ],
    }),
    announceApiTarget,
  ],
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
    },
  },
  server: {
    fs: { allow: [webRoot] },
    proxy: {
      "/api/v1": apiProxy,
    },
    // Edits written through a bind mount (e.g. by an agent in a container) do
    // not always reach a watcher on the host as filesystem events. Set
    // VITE_USE_POLLING=1 if hot reload misses changes.
    watch: process.env.VITE_USE_POLLING
      ? { usePolling: true, interval: 300 }
      : undefined,
  },
  build: {
    outDir,
    emptyOutDir: true,
    rollupOptions: {
      output: {
        // Vite 8 bundles with Rolldown, which takes the same five vendor chunks as
        // `codeSplitting.groups` matched on module id rather than as the map of
        // chunk name to entry module Rollup's `manualChunks` accepted (an object
        // there is a type error here, and `manualChunks` itself is deprecated).
        // Each group still pulls its own dependency graph in with it
        // (includeDependenciesRecursively defaults to true), which is what the
        // entry-module form used to express.
        codeSplitting: {
          groups: [
            // First, because a tie in `priority` is broken by array order and
            // React must not be absorbed into whichever vendor group happens to
            // reach it first. The trailing separator keeps this off react-icons,
            // react-markdown and react-aria-components.
            {
              name: "react",
              test: /[\\/]node_modules[\\/](react|react-dom|scheduler)[\\/]/,
            },
            { name: "heroui", test: /[\\/]node_modules[\\/]@heroui[\\/]/ },
            {
              name: "tanstack-query",
              test: /[\\/]node_modules[\\/]@tanstack[\\/]react-query[\\/]/,
            },
            // Its own chunk rather than folded in with React. The router pulls in
            // @tanstack/router-core, history and store, and putting that graph in
            // the react chunk reorders the entry's imports enough that HeroUI
            // evaluates before React's exports exist ("Cannot read properties of
            // undefined (reading 'createContext')" at first paint).
            {
              name: "tanstack-router",
              test: /[\\/]node_modules[\\/]@tanstack[\\/]react-router[\\/]/,
            },
            // recharts (and its d3 deps) is a large, self-contained vendor lib. Split
            // it out so it loads with the chart-bearing route bundles, not the shell.
            { name: "recharts", test: /[\\/]node_modules[\\/]recharts[\\/]/ },
          ],
        },
      },
    },
  },
  test: {
    globals: true,
    setupFiles: ["./src/tests/setup.ts"],
    // Node 26 installs its own Web Storage globals, and vitest's jsdom
    // environment leaves a global the process already defines alone. So Node's
    // pair shadows jsdom's: `localStorage` reads as undefined (its getter wants
    // --localstorage-file), and `sessionStorage` is worse for working, because
    // Node's is one per process where jsdom's is rebuilt per test file. Node's
    // storage is also file-backed and survives the run, which is not what a
    // test suite wants from `localStorage`. Opting the test process out hands
    // both globals back to the DOM environment that owns them.
    execArgv: [webStorageOptOut],
    // `vitest run` defaults to every core but one, which starves a second checkout
    // testing at the same time.
    maxWorkers: process.env.CI ? undefined : "50%",
    css: true,
    // Vitest owns the component tests under src/; the Playwright specs in e2e/
    // run in a real browser and must not be collected here.
    //
    // `.storybook/` is in the list because that directory is outside every
    // tsconfig and outside biome's includes, so nothing checked it at all, and
    // the catalog's fetch stub turned out to be sending every story's
    // organization query to the real network. Its routing now lives in a module
    // with no side effects (`apiRouting.ts`) and is tested here, as is the theme
    // decorator, which is what makes those pull request gates rather than
    // something the main-only smoke run finds later.
    //
    // Building a jsdom costs more than most plain `.ts` tests take to run, so
    // those start without one. A `.ts` test that needs the DOM opens with
    // `// @vitest-environment jsdom`.
    projects: [
      {
        extends: true,
        test: {
          name: "dom",
          environment: "jsdom",
          include: [
            "src/**/*.{test,spec}.tsx",
            ".storybook/**/*.{test,spec}.tsx",
          ],
        },
      },
      {
        extends: true,
        test: {
          name: "node",
          environment: "node",
          include: [
            "src/**/*.{test,spec}.ts",
            ".storybook/**/*.{test,spec}.ts",
          ],
        },
      },
    ],
  },
})
