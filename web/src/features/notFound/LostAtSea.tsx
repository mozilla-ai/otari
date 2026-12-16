import { type RefObject, useEffect, useId, useRef, useState } from "react"

import { usePrefersReducedMotion } from "@/shared/hooks/usePrefersReducedMotion"

import "./lostAtSea.css"

export function Fish() {
  return (
    <g fill="currentColor">
      <path d="M0 4h1V3h2V2h2V1h3V0h2v3h2v1h1V3h1V2h2v6h-2V7h-1V6h-1v1h-2v1H8v2H6V8H3V7H1V6H0Z" />
      <path fill="var(--color-background)" d="M3 4h2v2H3z" />
    </g>
  )
}

/** How far the face turns toward the pointer, in art pixels: it rests on the grid. */
function gazeOffset(
  pointer: number,
  start: number,
  size: number,
  reach: number,
) {
  const offset = (pointer - start - size / 2) / (size / 2)
  return Math.round(Math.max(-1, Math.min(1, offset)) * reach)
}

/**
 * Turns the sea lion's face toward a mouse anywhere on the page, so it watches
 * the reader reach for the buttons below it. One write per frame, outside React.
 */
function useGaze(
  sceneRef: RefObject<SVGSVGElement | null>,
  isEnabled: boolean,
) {
  useEffect(() => {
    const scene = sceneRef.current
    if (!scene || !isEnabled) return
    let pointer: { x: number; y: number } | null = null
    let frame = 0
    const look = () => {
      frame = 0
      if (!pointer) {
        scene.style.removeProperty("--gaze")
        return
      }
      const bounds = scene.getBoundingClientRect()
      const x = gazeOffset(pointer.x, bounds.left, bounds.width, 2)
      const y = gazeOffset(pointer.y, bounds.top, bounds.height, 1)
      scene.style.setProperty("--gaze", `translate(${x}px, ${y}px)`)
    }
    const follow = (next: typeof pointer) => {
      pointer = next
      if (!frame) frame = requestAnimationFrame(look)
    }
    const onMove = (event: PointerEvent) =>
      follow(
        event.pointerType === "mouse"
          ? { x: event.clientX, y: event.clientY }
          : null,
      )
    const onLeave = () => follow(null)
    window.addEventListener("pointermove", onMove, { passive: true })
    document.documentElement.addEventListener("pointerleave", onLeave)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener("pointermove", onMove)
      document.documentElement.removeEventListener("pointerleave", onLeave)
      scene.style.removeProperty("--gaze")
    }
  }, [sceneRef, isEnabled])
}

export function LostAtSea({ fish }: { fish: number }) {
  const reducedMotion = usePrefersReducedMotion()
  const sceneRef = useRef<SVGSVGElement>(null)
  useGaze(sceneRef, !reducedMotion)
  const [caught, setCaught] = useState(0)
  if (reducedMotion && caught !== fish) setCaught(fish)

  // Each toss keeps its own flight when the next one starts.
  const flights = Array.from(
    { length: fish - caught },
    (_, index) => caught + index + 1,
  )
  const pose = flights.length ? "fishing" : caught ? "fed" : "waiting"
  const crowned = caught > 0 && caught % 4 === 0
  const id = useId()
  const four = `${id}-four`
  const glint = `${id}-glint`
  const gull = `${id}-gull`
  const stipple = `${id}-stipple`
  const paw = `${id}-paw`
  const spray = `${id}-spray`

  return (
    <svg
      ref={sceneRef}
      role="img"
      aria-label={
        crowned
          ? "404. A crowned sea lion peeks through the life ring."
          : "404. A sea lion peeks through a life ring between two fours."
      }
      className="lost-at-sea h-auto w-full max-w-[48rem] select-none"
      viewBox="0 0 256 112"
      shapeRendering="crispEdges"
    >
      <defs>
        <pattern
          id={stipple}
          width="2"
          height="2"
          patternUnits="userSpaceOnUse"
        >
          <path fill="var(--ink)" d="M0 0h1v1H0zM1 1h1v1H1z" />
        </pattern>
        <path id={glint} d="M2 0h1v2h2v1H3v2H2V3H0V2h2z" />
        <path
          id={gull}
          d="M0 0h3v1h2v1h1V1h2V0h3v1H9v1H7v1H6v1H5V3H4V2H2V1H0z"
        />

        {/* The face, bevel and submerged edge share a single pixel grid. */}
        <g id={four}>
          <path
            fill="var(--ink)"
            d="M24 0h22v2h2v2h2v32h4v2h2v2h2v17h-8v13H28v-2h-2v-2h-2v-9H4v-2H2v-2H0V36h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2V9h2V6h2V3h2V0z"
          />
          <path
            fill="var(--deep)"
            d="M4 40h32V4h10v2h2v32h-2v12h8V40h2v15H48v13H30v-2H28v-4h14v-9H6v-2H4z"
          />
          <path
            fill="var(--sea)"
            d="M26 2h18v36h8v13h-8v13H26V51H2V37h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2z"
          />
          <path
            fill="var(--ink)"
            d="M26 19h2v20H14v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2z"
          />
          <path
            fill="var(--color-background)"
            d="M26 25v12h-8v-1h2v-3h2v-3h2v-3h2z"
          />
          <path
            fill="var(--light)"
            d="M26 2h18v2H26v2h-2v3h-2v3h-2v3h-2v3h-2v3h-2v3h-2v3h-2v3H8v3H6v3H4v3H2v-2h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2v-3h2V7h2V4h2zM28 19h2v22H14v-2h14zM44 38h8v2h-8zM26 51h2v11h-2z"
          />
          <path
            fill="var(--deep)"
            d="M42 4h2v34h-2zM2 49h26v2H2zM42 49h10v2h-8v13H26v-2h16z"
          />
          <path
            fill={`url(#${stipple})`}
            opacity=".37"
            d="M4 46h22v3H4zM39 32h3v6h-3zM28 58h14v4H28zM42 46h10v3H42z"
          />
          <path
            fill="var(--foam)"
            d="M28 4h8v1h-8zM24 7h2v2h-2zM4 39h2v5H4zM7 39h2v1H7zM38 4h2v1h-2zM30 7h2v2h-2z"
          />
        </g>

        <g id={paw}>
          <path
            fill="var(--ink)"
            d="M0 7h2V4h2V2h3V0h6v2h3v3h1v5h-2v3h-2v2h-3v2H4v-1H1v-3H0z"
          />
          <path fill="var(--fur)" d="M2 8h2V5h2V3h6v1h2v6h-2v2h-2v2H4v-1H2z" />
          <path fill="var(--shade)" d="M4 12h3v-2h3V9h2V6h2v4h-2v2h-2v2H4z" />
          <path fill="var(--shine)" d="M3 8h2V6h2V4h4v1H8v2H6v2H3z" />
          <path fill="var(--ink)" d="M4 12h1v3H4zM7 11h1v4H7z" />
        </g>
        <g id={spray} fill="var(--sea)">
          <path d="M0 8h4v2h3v2h2v3h4v2H5v-3H3v-3H0zM10 3h3v2h2v5h-3V7h-2zM2 0h2v3H2zM-5 12h2v2h-2z" />
          <path fill="var(--light)" d="M0 8h3v1H0zM10 3h2v2h-2zM6 14h2v2H6z" />
        </g>
      </defs>

      {/* Sky */}
      <g className="dark:hidden">
        <path
          fill="var(--light)"
          d="M22 18h8v1h3v2h2v3h1v8h-1v3h-2v2h-3v1h-8v-1h-3v-2h-2v-3h-1v-8h1v-3h2v-2h3z"
        />
        <path
          fill="var(--sea)"
          d="M25 11h2v4h-2zM25 41h2v4h-2zM9 27h4v2H9zM39 27h4v2h-4zM14 16h2v2h-2zM16 18h1v1h-1zM36 17h2v2h-2zM38 16h1v1h-1zM14 38h2v2h-2zM16 37h1v1h-1z"
        />
        <path
          fill="var(--mist)"
          d="M4 51h4v-3h4v-3h7v1h3v4h5v2h7v2H4zM56 14h6v-3h3V8h9v2h3v3h6v2h5v1H56zM199 37h8v-3h3v-4h3v-2h9v2h3v3h4v-2h6v2h3v4h6v2h-45z"
        />
        <path
          fill="var(--light)"
          d="M1 54h30v1H1zM10 58h9v1h-9zM58 16h27v1H58zM79 19h5v1h-5zM218 39h31v1h-31zM233 43h10v1h-10z"
        />
        <g fill="var(--color-text-muted)">
          <use href={`#${gull}`} x="98" y="7" />
          <use href={`#${gull}`} x="168" y="8" />
          <use href={`#${gull}`} x="184" y="14" />
        </g>
      </g>
      <g className="hidden dark:block" fill="var(--light)">
        <path d="M24 16h6v1h-3v2h-2v3h-1v6h2v3h3v2h7v-1h2v2h-2v2h-3v2H22v-1h-3v-2h-2v-3h-2V22h2v-3h3v-2h4z" />
        <use href={`#${glint}`} x="9" y="42" />
        <use href={`#${glint}`} x="56" y="10" />
        <use href={`#${glint}`} x="93" y="22" />
        <use href={`#${glint}`} x="174" y="10" />
        <use href={`#${glint}`} x="230" y="29" />
        <path d="M7 23h1v1H7zM22 52h2v2h-2zM41 19h2v2h-2zM62 15h1v1h-1zM76 8h2v2h-2zM105 14h1v1h-1zM147 11h2v2h-2zM159 17h1v1h-1zM187 9h1v1h-1zM209 16h2v2h-2zM222 11h1v1h-1zM240 41h2v2h-2zM246 23h1v1h-1z" />
      </g>

      {/* Water behind the figures */}
      <path
        fill="var(--mist)"
        d="M2 73h25v-2h194v2h30v3h-6v4h9v2h-7v3h-8v3h8v1h-16v2h-10v2h-9v3h-24v3H60v-2H47v-2H35v-3H20v-3H9v-2h8v-3H3v-2h5v-4H2z"
      />
      <path
        fill="var(--sea)"
        d="M4 72h22v1H4zM12 69h6v1h-6zM23 70h11v2H23zM222 71h18v1h-18zM243 72h8v1h-8zM231 68h5v1h-5z"
      />
      <use href={`#${four}`} x="29" y="21" />
      <use href={`#${four}`} x="169" y="21" />

      {/* Life ring */}
      <g transform="translate(128 54)">
        <path
          fill="var(--ink)"
          d="M-9-37H9v1h5v2h4v2h4v2h3v3h3v3h2v3h2v4h2v4h2v5h1V9h-1v5h-2v4h-2v4h-2v3h-3v3h-3v2h-3v2h-4v2h-4v2h-5v1H-9v-1h-5v-2h-4v-2h-4v-2h-3v-3h-3v-3h-2v-3h-2v-4h-2v-4h-2V8h-1V-9h1v-5h2v-4h2v-4h2v-3h3v-3h3v-2h3v-2h4v-2h4v-2H-9z"
        />
        <path
          fill="var(--foam)"
          d="M-8-35H8v1h5v2h4v2h4v2h3v3h2v2h2v3h2v4h2v4h2v5h1V8h-1v5h-2v4h-2v4h-2v3h-3v2h-2v2h-3v2h-4v2h-4v2H7v1H-8v-1h-5v-2h-4v-2h-4v-2h-3v-3h-2v-2h-2v-3h-2v-4h-2v-4h-2V7h-1V-8h1v-5h2v-4h2v-4h2v-3h3v-2h2v-2h3v-2h4v-2h4v-2H-8z"
        />
        <path
          fill="var(--sea)"
          d="M-12-34h4v-1H8v1h4v4h-1v4h-2v5H-9v-5h-2v-4h-1zM-34-12h5v1h4v2h4V9h-5v2h-4v1h-4V7h-1V-8h1zM34-12h-5v1h-4v2h-4V9h5v2h4v1h4V8h1V-7h-1zM-12 34v-4h1v-4h2v-5H9v5h2v4h1v4H7v1H-8v-1z"
        />
        <path
          fill="var(--light)"
          d="M-8-34H8v2H-8zM-11-33h3v2h-3zM-34-8h2V7h-2zM-33-11h2v3h-2zM30-11h2v3h-2z"
        />
        <path
          fill="var(--deep)"
          opacity=".6"
          d="M33-7h2V8h-1v5h-2v4h-2v4h-2v3h-3v2h-2v2h-3v2h-4v2h-4v2H7v1H-8v-1h-5v-2h-4v-2h-4v-2h-3v-3h-2v-2h-2v-3h-2v-4h2v2h2v3h2v2h3v2h3v2h4v2h5v1H8v-1h5v-2h5v-2h3v-2h3v-2h2v-3h2v-3h2v-4h2V5h1z"
        />
        <path
          fill="var(--ink)"
          d="M-7-25H7v1h4v2h4v2h3v3h3v3h2v4h1v4h1V7h-1v4h-2v4h-2v3h-3v3h-3v2h-4v1H6v1H-7v-1h-4v-2h-4v-2h-3v-3h-3v-3h-2v-4h-1V6h-1V-7h1v-4h2v-4h2v-3h3v-3h3v-2h4v-1H-7z"
        />
        <path
          fill="var(--mist)"
          d="M-6-23H6v1h4v2h4v2h3v3h2v3h2v4h1v4h1V8h-2v4h-2v3h-3v2H-17v-2h-2v-3h-2V9h-1V5h-1V-6h1v-4h2v-4h2v-3h3v-2h3v-2h4v-1h2z"
        />
      </g>

      {/* Sea lion */}
      <g className={pose}>
        <g transform="translate(128 56)">
          <path
            fill="var(--ink)"
            d="M-18 13h2V5h32v8h2v5h-3v2h-4v2h-4v1H-7v-1h-4v-2h-4v-2h-3z"
          />
          <path
            fill="var(--shade)"
            d="M-16 13h2V8h28v5h2v4h-3v2H9v1H6v1H-6v-1h-4v-2h-3v-2h-3z"
          />
          <path fill="var(--shine)" d="M-9 6H9v12H6v2H-6v-2h-3z" />
          <g className="sea-lion">
            <path
              fill="var(--ink)"
              d="M-7-21H7v1h4v2h3v2h2v2h2v3h2v3h2v6h-1v3h1v7h-2v3h-3v2h-3v2h-4v1H6v1H-6v-1h-4v-1h-4v-2h-3v-2h-3V8h-2V1h1v-3h-1v-6h2v-3h2v-3h2v-2h2v-2h3v-2h4z"
            />
            <path
              fill="var(--fur)"
              d="M-7-19H7v1h4v2h2v2h3v3h2v5h2v3h-2v4h2v6h-2v3h-3v2h-4v2H6v1H-6v-1h-5v-2h-4v-2h-3V7h-2V1h2v-4h-2v-3h2v-5h2v-3h3v-2h2v-2h4z"
            />
            <path
              fill="var(--shade)"
              d="M7-18h4v2h2v2h3v3h2v5h2v3h-2v4h2v6h-2v3h-3v2h-4v2H6v1H-6v-1h-5v-2h-4v-2h-3V7h-2V4h2v2h2v2h4v1h24V7h3V3h1V-7h-1v-4h-2v-3h-3v-2H7z"
            />
            <path
              fill="var(--shine)"
              d="M-7-19H6v1h3v1H-6v1h-4v2h-3v2h-2v4h-2v-3h1v-3h3v-2h2v-2h4zM-19 1h2v4h-2z"
            />
            <path
              fill="var(--foam)"
              d="M-7-18h5v1h-5zM-10-17h2v1h-2zM-14-12h1v2h-1z"
            />
            <g className="sea-lion-face">
              <path fill="var(--foam)" d="M-13-9h4v1h-4zM9-9h4v1H9z" />
              <g className="sea-lion-eyes">
                <path
                  fill="var(--ink)"
                  d="M-13-6h5v1h1v7h-1v1h-5V2h-1v-7h1zM8-6h5v1h1v7h-1v1H8V2H7v-7h1z"
                />
                <path
                  fill="var(--foam)"
                  d="M-12-5h3v3h-3zM-13 0h1v1h-1zM9-5h3v3H9zM8 0h1v1H8z"
                />
                <path fill="var(--light)" d="M-11 1h3v1h-3zM10 1h3v1h-3z" />
              </g>
              <path
                className="sea-lion-smile"
                fill="var(--ink)"
                d="M-14-2h2v-2h4v2h2v2h-2v-2h-4v2h-2zM6-2h2v-2h4v2h2v2h-2v-2H8v2H6z"
              />
              <path fill="var(--light)" d="M-16 3h6v2h-6zM10 3h6v2h-6z" />
              <path
                fill="var(--foam)"
                d="M-4 0h8v2h4v2h2v6H8v2H5v2H-5v-2h-3v-2h-2V4h2V2h4z"
              />
              <path
                fill="var(--ink)"
                d="M-4 1h8v3H2v1H1v2h1v1h3V6h1v3H1V8h-2v1h-5V6h1v2h3V7h1V5h-1V4h-2zM-7 4h1v1h-1zM6 4h1v1H6z"
              />
              <path fill="var(--shine)" d="M-3 2h3v1h-3z" />
              <path
                className="sea-lion-mouth"
                fill="var(--ink)"
                d="M-5 8H5v3H4v2H2v1h-4v-1h-2v-2h-1z"
              />
              <path
                className="sea-lion-mouth"
                fill="var(--sea)"
                d="M-2 11h4v2h-4z"
              />
              <path
                fill="var(--ink)"
                d="M-24 4h6v1h5v1h3v1h-6V6h-8zM-25 10h5V9h5V8h5v1h-4v1h-5v1h-6zM-20 14h3v-2h3v-1h4v1h-3v1h-3v2h-4zM24 4h-6v1h-5v1h-3v1h6V6h8zM25 10h-5V9h-5V8h-5v1h4v1h5v1h6zM20 14h-3v-2h-3v-1h-4v1h3v1h3v2h4z"
              />
            </g>
            {crowned && (
              <g transform="translate(-10 -28)">
                <g className="crown">
                  <path
                    fill="var(--ink)"
                    d="M0 0h3v1h2v2h2V1h2v-2h2v2h2v2h2V1h2V0h3v8h-1v3H1V8H0z"
                  />
                  <path
                    fill="var(--light)"
                    d="M2 3h2v2h4V3h1V2h2v1h1v2h4V3h2v4H2zM3 8h14v1H3z"
                  />
                </g>
              </g>
            )}
          </g>
        </g>

        <use href={`#${paw}`} x="102" y="69" />
        <use href={`#${paw}`} transform="translate(154 69) scale(-1 1)" />

        {/* Breaking waves and reflections */}
        <use href={`#${spray}`} x="23" y="66" />
        <use href={`#${spray}`} transform="translate(235 66) scale(-1 1)" />
        <path
          fill="var(--deep)"
          d="M25 82h12v-2h8v2h7v1h12v-2h5v-1h7v2h10v2h9v-1h9v2h9v2h8v1h16v-1h6v-2h9v-2h14v-2h11v1h9v2h10v-2h6v-2h8v1h6v2h8v-2h10v2h-4v2h-8v2h-10v1h-17v1h-21v2h-23v1h-44v-1H91v-2H70v1H58v-1H41v-2H31v-2h-6z"
        />
        <path
          fill="var(--sea)"
          d="M14 84h17v-2h8v-2h5v2h5v2h8v2h18v-1h9v-2h7v-2h5v2h5v2h7v2h5v2h25v-1h11v-2h7v-2h7v-2h4v2h7v2h17v-2h7v-2h4v-1h6v2h4v2h10v-1h12v2h-5v2h-12v2h-16v2h-12v2h-17v-2h-13v2h-9v2h-17v2h-13v-2h-12v-2h-8v-2H81v2H63v-2H51v-2h-9v-2H25v-2H14z"
        />
        <path
          fill="var(--light)"
          d="M12 82h18v1H12zM35 83h5v-2h4v2h5v2H35zM61 87h14v1H61zM80 86h5v-2h5v-2h5v2h5v2h6v2H80zM104 91h28v2h-28zM150 88h13v-2h5v1h4v2h-22zM182 90h19v1h-19zM196 84h6v-2h5v2h5v2h-16zM225 87h12v1h-12zM40 95h19v1H40zM71 97h12v1H71zM91 96h18v2H91zM137 99h19v1h-19zM165 97h20v1h-20zM192 95h24v1h-24z"
        />
        <g className="ripples">
          <path
            fill="var(--color-background)"
            d="M26 86h9v1h-9zM54 90h9v1h-9zM78 90h14v2H78zM113 94h12v1h-12zM140 92h15v1h-15zM168 91h11v1h-11zM210 87h8v1h-8zM201 89h4v1h-4z"
          />
          <path
            fill="var(--sea)"
            d="M2 86h5v1H2zM8 90h13v1H8zM31 92h9v1h-9zM55 96h17v1H55zM65 100h5v1h-5zM85 99h14v1H85zM105 102h10v1h-10zM116 100h22v1h-22zM124 105h10v1h-10zM141 102h7v1h-7zM159 99h15v1h-15zM185 96h9v1h-9zM210 92h14v1h-14zM231 90h11v1h-11zM247 85h6v1h-6z"
          />
        </g>
        <path
          fill="var(--foam)"
          d="M38 81h5v1h-5zM43 83h4v1h-4zM87 84h3v2h-3zM90 82h5v1h-5zM94 84h4v1h-4zM162 85h6v1h-6zM201 82h6v1h-6z"
        />
        <g className="glints" fill="var(--sea)">
          <use href={`#${glint}`} x="30" y="44" />
          <use href={`#${glint}`} x="84" y="50" />
          <use href={`#${glint}`} x="168" y="41" />
          <use href={`#${glint}`} x="231" y="52" />
        </g>
        {caught > 0 && (
          <g
            key={`heart-${caught}`}
            transform={
              caught % 2 === 0
                ? "translate(252 0) scale(-1 1)"
                : "translate(4 0)"
            }
          >
            <g className="thank-you">
              <path
                fill="var(--ink)"
                d="M153 18h2v-2h5v2h2v-2h5v2h2v6h-2v2h-2v2h-2v2h-4v-2h-2v-2h-2v-2h-2z"
              />
              <path
                fill="var(--sea)"
                d="M155 18h4v2h4v-2h4v6h-2v2h-2v2h-4v-2h-2v-2h-2z"
              />
              <path fill="var(--foam)" d="M156 19h2v2h-2z" />
            </g>
          </g>
        )}
        {flights.map((flight) => (
          <g
            key={flight}
            transform={
              flight % 2 === 0 ? "translate(256 0) scale(-1 1)" : undefined
            }
          >
            <g className="splash" fill="var(--sea)">
              <path d="M225 74h2v3h-2zM231 71h2v4h-2zM237 75h3v2h-3z" />
              <path fill="var(--light)" d="M228 78h4v2h-4zM235 70h1v2h-1z" />
            </g>
            <g className="flying-fish text-foreground">
              <g
                className="fish-arc"
                onAnimationEnd={() =>
                  setCaught((last) => Math.max(last, flight))
                }
              >
                <g transform="translate(-8 -5)">
                  <path
                    fill="var(--color-background)"
                    d="M-1 3h1V2h2V1h2V0h3v-1h4v3h2V1h4v8h-4V8h-2v1H9v2H5V9H2V8H0V7h-1z"
                  />
                  <Fish />
                </g>
              </g>
            </g>
          </g>
        ))}
      </g>
    </svg>
  )
}
