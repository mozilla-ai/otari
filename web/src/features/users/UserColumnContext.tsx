import {
  createContext,
  type ReactNode,
  useContext,
  useMemo,
  useState,
} from "react"

interface UserColumnState {
  isShown: boolean
  report: (isShown: boolean) => void
}

const UserColumnContext = createContext<UserColumnState | null>(null)

/** Lets a filter bar learn whether the table beside it draws its User column. */
export function UserColumnProvider({ children }: { children: ReactNode }) {
  const [isShown, report] = useState(false)
  const value = useMemo(() => ({ isShown, report }), [isShown])
  return (
    <UserColumnContext.Provider value={value}>
      {children}
    </UserColumnContext.Provider>
  )
}

export function useUserColumnState(): UserColumnState | null {
  return useContext(UserColumnContext)
}
