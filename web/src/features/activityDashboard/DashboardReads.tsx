import HomeReads from "@/features/home/HomeReads"
import { useHomeAccount } from "@/features/home/overlayHomeAccount"
import { useOwnActivity } from "./useOwnActivity"
import { useOwnLimit } from "./useOwnLimit"

/** What Activity opens on: the caller's own calls, or what Home reads where there are none. */
export default function DashboardReads() {
  const { read, isOthers } = useOwnActivity()
  if (isOthers) return <HomeReads />
  return read.isError ? null : <BesideReads />
}

function BesideReads() {
  useOwnLimit()
  useHomeAccount()
  return null
}
