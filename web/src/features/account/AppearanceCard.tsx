import { Section } from "@/design-system/layout/Section"
import { Segmented } from "@/design-system/navigation/Segmented"
import { type ThemePreference, useTheme } from "@/shared/hooks/useTheme"

const OPTIONS: { value: ThemePreference; label: string }[] = [
  { value: "light", label: "Light" },
  { value: "dark", label: "Dark" },
]

/**
 * Light or dark for this browser. Until one is chosen the dashboard follows the
 * operating system, and the control shows what that resolved to.
 */
export function AppearanceCard() {
  const { resolved, setPreference } = useTheme()

  return (
    <Section aria-labelledby="account-appearance-title">
      <h2 id="account-appearance-title" className="text-title">
        Appearance
      </h2>
      <Segmented
        label="Appearance"
        size="md"
        options={OPTIONS}
        value={resolved}
        onChange={(next) => setPreference(next as ThemePreference)}
        onReselect={() => setPreference(resolved)}
      />
    </Section>
  )
}
