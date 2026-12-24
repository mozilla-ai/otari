import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import type { ReactNode } from "react"
import { useState } from "react"
import { AuthProvider, useAuth } from "@/features/auth/AuthContext"
import { defaultQueryRetry } from "@/shared/api/client"
import { refetchUnlessJustRead } from "@/shared/api/freshness"
import { ThemeProvider } from "@/shared/hooks/useTheme"
import { ToastProvider } from "@/shared/hooks/useToast"

export function Provider({ children }: { children: ReactNode }) {
  const [queryClient] = useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            refetchOnMount: refetchUnlessJustRead,
            refetchOnWindowFocus: false,
            retry: defaultQueryRetry,
          },
        },
      }),
  )

  return (
    <QueryClientProvider client={queryClient}>
      {/* Outside the auth gate: the sign-in screen is painted in the operator's
          chosen theme too, and the preference is a browser one rather than
          anything the session owns. */}
      <ThemeProvider>
        <AuthProvider>
          <SessionToasts>{children}</SessionToasts>
        </AuthProvider>
      </ThemeProvider>
    </QueryClientProvider>
  )
}

/** The toast queue, emptied whenever the operator signs out or back in. */
function SessionToasts({ children }: { children: ReactNode }) {
  const { isAuthenticated } = useAuth()
  return <ToastProvider session={isAuthenticated}>{children}</ToastProvider>
}
