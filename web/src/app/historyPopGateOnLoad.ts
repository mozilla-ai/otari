/**
 * Runs `installHistoryPopGate` as this module is evaluated. `main.tsx` imports
 * it ahead of the router module, so its listener is the first on `popstate`.
 */
import { installHistoryPopGate } from "@/shared/helpers/historyPopGate"

installHistoryPopGate(window)
