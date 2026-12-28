// The browser stand-ins patch jsdom, so a test running without one skips them.
if (typeof window !== "undefined") await import("./setupDom")

export {}
