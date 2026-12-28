import { afterEach, expect, it } from "vitest"
import DashboardReads from "@/features/activityDashboard/DashboardReads"
import {
  newActivity,
  swapActivity,
} from "@/features/activityDashboard/newActivity"
import HomeReads from "@/features/home/HomeReads"
import { PAGE_READS } from "./pageReads"

afterEach(async () => {
  if (newActivity()) await swapActivity()
})

it("reads ahead for whichever Activity page is on", async () => {
  expect((await PAGE_READS["/"]?.())?.default).toBe(HomeReads)
  await swapActivity()
  expect((await PAGE_READS["/"]?.())?.default).toBe(DashboardReads)
})
