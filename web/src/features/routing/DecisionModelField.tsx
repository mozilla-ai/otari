import { Link } from "@tanstack/react-router"
import { useState } from "react"

import {
  ComboBoxField,
  type ComboBoxOption,
} from "@/design-system/forms/ComboBoxField"
import { TextArea } from "@/design-system/forms/TextArea"
import { useDecisionModels } from "@/shared/api/decisionModels"

// The two fields of a smart-routing policy: which decision model is asked, and
// what it is told the routing must be. They live together because neither means
// anything without the other: a decision model with no criteria chooses
// arbitrarily, and criteria with no decision model chooses nothing.
//
// The picker is a combo box that allows free text on purpose. The stored models
// are the list, and they are what an operator normally picks, but a policy
// written in config.yml names one too, and a list that refused what it had not
// loaded yet would make the form unusable for the moment the read is in flight.

export function DecisionModelField({
  value,
  onChange,
  isRequired,
}: {
  value: string
  onChange: (value: string) => void
  isRequired?: boolean
}) {
  const models = useDecisionModels()
  const [query, setQuery] = useState("")
  const stored = models.data?.data ?? []
  // The field does no filtering of its own (see `ComboBoxField`), so the query is
  // what narrows the list. A selector or its provider matches, which is what an
  // operator types: `jev` for the model, `typesafe` for the vendor.
  const term = query.trim().toLowerCase()
  const options: ComboBoxOption[] = stored
    .filter(
      (entry) =>
        !term ||
        entry.selector.toLowerCase().includes(term) ||
        entry.provider.toLowerCase().includes(term),
    )
    .map((entry) => ({
      value: entry.selector,
      label: entry.selector,
      hint: entry.provider,
    }))
  const isRefused = models.isError

  return (
    <ComboBoxField
      label="Decision model"
      value={value}
      onChange={onChange}
      onQueryChange={setQuery}
      options={options}
      isRequired={isRequired}
      // Typing stands, so a model the list does not carry yet (or a read that
      // was refused) is still usable.
      allowsCustomValue
      placeholder="typesafe:jev-latest"
      // Nothing stored is the one case the link below is the answer to. A read
      // that failed says so instead, rather than telling the operator to add a
      // model that may already be there.
      isSourceEmpty={!models.isLoading && stored.length === 0}
      emptyMessage={
        isRefused ? (
          "Nothing to pick from: the stored decision models could not be read."
        ) : (
          <>
            No decision model is stored yet. Add one on the{" "}
            <Link to="/admin/recommender" className="text-link hover:underline">
              Subagent router page
            </Link>
            , then pick it here. A selector can be typed either way.
          </>
        )
      }
      noMatchesMessage="No stored decision model matches. It is sent exactly as typed."
      description={
        isRefused
          ? "The stored decision models could not be read. Type the selector; it is sent exactly as typed."
          : "Asked which candidate serves a task, once per session rather than once per request."
      }
    />
  )
}

export function SmartRoutingCriteriaField({
  value,
  onChange,
  isRequired,
}: {
  value: string
  onChange: (value: string) => void
  isRequired?: boolean
}) {
  return (
    <TextArea
      label="Criteria"
      value={value}
      onChange={onChange}
      isRequired={isRequired}
      rows={4}
      placeholder="Prefer the cheapest model that can finish the task well. Use the largest only for architecture, security, or an ambiguous bug."
      description={
        <span>
          How the routing must be, in plain words. The decision model reads this
          with the task and picks one of the models below.
        </span>
      }
    />
  )
}
