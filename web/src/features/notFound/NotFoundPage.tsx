import { buttonVariants } from "@heroui/react"
import { Link } from "@tanstack/react-router"
import { useState } from "react"
import { FiArrowLeft } from "react-icons/fi"

import { Button } from "@/design-system/actions/Button"
import { Fish, LostAtSea } from "./LostAtSea"

export function NotFoundPage({ path }: { path: string }) {
  const [fish, setFish] = useState(0)

  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-6 pb-[6svh] text-center">
      <LostAtSea fish={fish} />
      <div className="flex w-full max-w-prose flex-col items-center gap-2">
        <h1 className="text-display">Page not found</h1>
        <code
          dir="ltr"
          className="max-w-full wrap-anywhere whitespace-pre-wrap text-mono-caption text-subtle"
        >
          {path}
        </code>
      </div>
      <div className="flex flex-wrap justify-center gap-3">
        <Link
          to="/"
          className={`${buttonVariants({ variant: "primary" })} min-h-11 touch-manipulation`}
        >
          <FiArrowLeft aria-hidden="true" className="size-4" />
          Back to dashboard
        </Link>
        <Button
          className="min-h-11 touch-manipulation"
          onPress={() => setFish((count) => count + 1)}
        >
          <svg
            aria-hidden="true"
            className="w-5"
            viewBox="0 0 16 10"
            shapeRendering="crispEdges"
          >
            <Fish />
          </svg>
          Toss a fish
        </Button>
        <span className="sr-only" role="status">
          {fish > 0 && `You tossed the sea lion ${fish} fish.`}
        </span>
      </div>
    </div>
  )
}
