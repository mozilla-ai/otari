import { Button, Drawer } from "@heroui/react"
import { Link } from "@tanstack/react-router"
import { useState } from "react"

import type { CatalogModelDetail, CatalogOffering } from "@/client"
import { CopyableValue, CopyField } from "@/design-system/actions/CopyField"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import {
  formatOfferingPrice,
  formatPricedRate,
  pricingUnitOf,
} from "@/features/models/pricingUnit"
import { API_ROOT } from "@/shared/api/client"
import { docsSourceHref } from "@/shared/helpers/docs"
import {
  buildEndpointRequest,
  type CatalogEndpoint,
} from "@/shared/helpers/endpointSnippets"
import { formatRate } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"
import { resolveSnippetBaseUrl } from "@/shared/helpers/requestSnippets"

import { filterRule, filterSentence, type LevelFilters } from "./filterNotes"
import { providerModelId } from "./modelKey"

// The way in to a model, beside the page rather than over it: a drawer from
// the right, so the offerings it talks about stay in view. Three steps: which
// provider answers (the gateway's pick, or one pinned by its selector), the
// API key, and the request to copy.

const GATEWAY_PICKS = "__gateway__"

/** The price the gateway's pick is at, as the sentence naming it reads. */
function cheapestPrice(offering: CatalogOffering): string {
  const pricing = offering.pricing
  if (pricing == null) return "no price"
  const unit = pricingUnitOf(pricing.unit)
  return unit === "token"
    ? `${formatRate(pricing.input_price_per_million)} per 1M in`
    : formatPricedRate(pricing.input_price_per_million, unit)
}

/** What a request sends for an offering: its short spelling where there is one. */
function selectorFor(offering: CatalogOffering): string {
  return offering.short_selector ?? offering.selector
}

export function UseModelDrawer({
  model,
  filters,
  isOpen,
  onOpenChange,
}: {
  /** Every offering, the organization's filtered ones marked `provider_filtered`. */
  model: CatalogModelDetail
  filters: LevelFilters
  isOpen: boolean
  onOpenChange: (open: boolean) => void
}) {
  const baseUrl = resolveSnippetBaseUrl()
  // A filtered offering never serves, so it is not one to pin.
  const allowed = model.offerings.filter(
    (offering) => !offering.provider_filtered,
  )
  // "Let the gateway choose" is only a choice where the gateway has indexed the
  // model and has an allowed offering to send it to; without an id to send,
  // the request has to name a provider, so the first offering stands as the
  // default rather than an option that would quietly pin one under a label
  // saying it had not.
  const gatewayPicks = Boolean(model.selector) && allowed.length > 0
  const fallback = gatewayPicks ? GATEWAY_PICKS : (allowed[0]?.selector ?? "")
  const [choice, setChoice] = useState(fallback)
  const [language, setLanguage] = useState("curl")
  // Keyed to its offering, so a refresh that moves the gateway's pick opens on
  // the new offering's first route.
  const [picked, setPicked] = useState({ offering: "", route: "" })

  // A pin the filters have since taken away (saved in another tab, say) falls
  // back to the default, and the drawer says why rather than emit a request
  // the gateway refuses.
  const isOffered =
    choice === GATEWAY_PICKS
      ? gatewayPicks
      : allowed.some((offering) => offering.selector === choice)
  const selected = isOffered ? choice : fallback
  const withdrawn = isOffered
    ? undefined
    : model.offerings.find(
        (offering) =>
          offering.selector === choice && offering.provider_filtered,
      )
  const cheapest =
    allowed.find((offering) => offering.selector === model.resolves_to) ??
    allowed[0]
  const pinned = allowed.find((offering) => offering.selector === selected)
  const sendAs = pinned
    ? selectorFor(pinned)
    : gatewayPicks
      ? (model.selector ?? "")
      : ""
  const offeringOptions = allowed.map((offering) => ({
    value: offering.selector,
    label: `${providerDisplayName(offering.provider)} · ${providerModelId(offering.selector)} · ${formatOfferingPrice(offering.pricing)}`,
  }))
  const options = gatewayPicks
    ? [
        { value: GATEWAY_PICKS, label: "Let the gateway choose" },
        ...offeringOptions,
      ]
    : offeringOptions
  // The routes of the offering that answers. Empty is "not known", so the
  // request falls back to chat rather than to a guess from the model's kind.
  const answering = (pinned ?? cheapest)?.selector ?? ""
  const routes = (pinned ?? cheapest)?.endpoints ?? []
  const route = picked.offering === answering ? picked.route : ""
  const shownRoute: CatalogEndpoint =
    routes.find((candidate) => candidate === route) ??
    routes[0] ??
    "/chat/completions"
  const request = sendAs
    ? buildEndpointRequest(shownRoute, {
        baseUrl,
        apiKey: "$OTARI_API_KEY",
        model: sendAs,
      })
    : undefined

  return (
    <Drawer isOpen={isOpen} onOpenChange={onOpenChange}>
      <Drawer.Trigger className="hidden">Open use this model</Drawer.Trigger>
      <Drawer.Backdrop className="bg-backdrop/30">
        {/* The content is the full-width lane the dialog slides in on; the
            width belongs to the dialog, or the lane shrinks and the panel
            lands at the left. */}
        <Drawer.Content placement="right">
          <Drawer.Dialog
            aria-label="Use this model"
            className="flex h-full w-[36rem] max-w-[85vw] flex-col"
          >
            <Drawer.Header className="border-b border-border px-6 py-4">
              <div className="flex items-start justify-between gap-3">
                <div className="flex min-w-0 flex-col gap-1">
                  <Drawer.Heading className="text-heading">
                    Use {model.name}
                  </Drawer.Heading>
                  {/* `CopyableValue` keeps the press off the drawer's drag
                      handle, which is everything outside its body: a drag
                      captures the pointer, which ends a text selection. */}
                  {sendAs ? (
                    <p className="text-sm text-muted">
                      Send{" "}
                      <CopyableValue value={sendAs} label="model selector">
                        <code className="text-mono-caption wrap-anywhere">
                          {sendAs}
                        </code>
                      </CopyableValue>{" "}
                      as <code className="text-mono-caption">model</code>.
                    </p>
                  ) : null}
                </div>
                <Button
                  size="sm"
                  variant="ghost"
                  onPress={() => onOpenChange(false)}
                >
                  Close
                </Button>
              </div>
            </Drawer.Header>
            <Drawer.Body className="otari-gutter flex flex-col gap-6 overflow-y-auto py-5 [--gutter:1.5rem]">
              <section className="flex flex-col gap-2">
                <h3 className="text-title">1. Which provider answers</h3>
                <p className="text-sm text-muted">
                  {model.selector ? (
                    <>
                      With the model id alone, the gateway sends the request to
                      the first offering in the catalog's order
                      {cheapest ? (
                        <>
                          , today{" "}
                          <code className="text-mono-caption">
                            {selectorFor(cheapest)}
                          </code>{" "}
                          at {cheapestPrice(cheapest)}
                        </>
                      ) : null}
                      . Pick a provider to pin one instead and send its
                      selector, which is the provider and this id:{" "}
                      <code className="text-mono-caption">
                        provider:{model.id}
                      </code>
                      .
                    </>
                  ) : (
                    <>
                      The gateway has not indexed this model yet, so a request
                      names a provider's selector. Pick one.
                    </>
                  )}
                </p>
                {withdrawn ? (
                  <InfoBanner tone="warning">
                    {filterSentence(
                      filterRule(filters, withdrawn, model.vendor),
                      withdrawn,
                      model.vendor,
                    )}
                    , so a request pinned to{" "}
                    <code className="text-mono-caption wrap-anywhere">
                      {selectorFor(withdrawn)}
                    </code>{" "}
                    is refused.{" "}
                    {sendAs
                      ? "The request below uses the default instead."
                      : `No other provider ${
                          withdrawn.filtered_by === "workspace"
                            ? "this workspace"
                            : "your organization"
                        } allows serves this model.`}
                  </InfoBanner>
                ) : null}
                {options.length > 0 ? (
                  <FilterSelect
                    ariaLabel="Provider"
                    value={selected}
                    onChange={(next) => {
                      setChoice(next)
                      setPicked({ offering: "", route: "" })
                    }}
                    options={options}
                  />
                ) : null}
                <p className="text-caption">
                  The response's{" "}
                  <code className="text-mono-caption">model</code> is what you
                  sent; pricing, budgets and usage follow the offering that
                  answered.
                </p>
              </section>

              <section className="flex flex-col gap-2">
                <h3 className="text-title">2. Get an API key</h3>
                <p className="text-sm text-muted">
                  Create a key on{" "}
                  <Link to="/keys" className="text-link hover:text-link-hover">
                    API keys
                  </Link>{" "}
                  and set it as an environment variable.
                </p>
                <CopyField
                  label="Environment"
                  value="export OTARI_API_KEY=sk-…"
                />
              </section>

              <section className="flex flex-col gap-2">
                <h3 className="text-title">3. Make your first request</h3>
                {routes.length > 1 ? (
                  <FilterSelect
                    ariaLabel="Route"
                    value={shownRoute}
                    onChange={(next) =>
                      setPicked({ offering: answering, route: next })
                    }
                    options={routes.map((candidate) => ({
                      value: candidate,
                      label: `${API_ROOT}${candidate}`,
                    }))}
                  />
                ) : null}
                {sendAs ? (
                  <p className="text-sm text-muted">
                    {routes.length === 0 ? (
                      <>
                        models.dev names no route for this offering, so this is
                        the chat request, to{" "}
                      </>
                    ) : (
                      <>Calls </>
                    )}
                    <code className="text-mono-caption">
                      POST {API_ROOT}
                      {shownRoute}
                    </code>
                    .
                    {request?.upload ? (
                      <>
                        {" "}
                        Replace{" "}
                        <code className="text-mono-caption">
                          {request.upload}
                        </code>{" "}
                        with the path to your own file.
                      </>
                    ) : null}
                    {request?.voice ? (
                      <>
                        {" "}
                        Voices differ by provider: if this one does not list{" "}
                        <code className="text-mono-caption">
                          {request.voice}
                        </code>
                        , use one it does.
                      </>
                    ) : null}
                  </p>
                ) : null}
                {request ? (
                  <>
                    <TabRow>
                      <Tab
                        isActive={language === "curl"}
                        onPress={() => setLanguage("curl")}
                      >
                        cURL
                      </Tab>
                      <Tab
                        isActive={language === "python"}
                        onPress={() => setLanguage("python")}
                      >
                        Python
                      </Tab>
                    </TabRow>
                    <CopyField
                      label={language === "curl" ? "cURL" : "Python"}
                      value={
                        language === "curl" ? request.curl : request.python
                      }
                      isMultiline
                    />
                    {language === "python" ? (
                      <p className="text-caption">
                        Needs{" "}
                        <code className="text-mono-caption">
                          pip install {request.pythonPackage}
                        </code>
                        .
                      </p>
                    ) : null}
                  </>
                ) : !sendAs ? (
                  <p className="text-sm text-muted">
                    No allowed provider serves this model, so there is no
                    request to make.
                  </p>
                ) : (
                  <p className="text-sm text-muted">
                    This route takes a model from the gateway's{" "}
                    <code className="text-mono-caption">
                      decision_providers
                    </code>
                    , not this offering's selector.{" "}
                    <DocsLink
                      href={docsSourceHref("api-reference.md", "decisions")}
                    >
                      How to ask for a decision
                    </DocsLink>
                  </p>
                )}
              </section>
            </Drawer.Body>
          </Drawer.Dialog>
        </Drawer.Content>
      </Drawer.Backdrop>
    </Drawer>
  )
}
