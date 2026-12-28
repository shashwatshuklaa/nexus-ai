import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import { apiClient, getDefaultAuthTabSync } from "../api/client.ts";
import {
  classifyRestoreFailure,
  performLogoutFlow,
  readSessionHint,
  selectActiveOrganization,
  writeSessionHint,
} from "../state/authHelpers.ts";
import type {
  LoginPayload,
  OrganizationMembershipSummary,
  RegisterPayload,
  UserSummary,
} from "../types/api.ts";

interface AuthContextValue {
  user: UserSummary | null;
  organizations: OrganizationMembershipSummary[];
  activeOrganization: OrganizationMembershipSummary | null;
  isInitializing: boolean;
  sessionNotice: string | null;
  clearSessionNotice: () => void;
  login: (payload: LoginPayload) => Promise<void>;
  register: (payload: RegisterPayload) => Promise<void>;
  logout: () => Promise<boolean>;
  refreshProfile: () => Promise<void>;
  switchOrganization: (organizationId: string) => Promise<void>;
  createOrganization: (name: string, slug?: string) => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<UserSummary | null>(null);
  const [organizations, setOrganizations] = useState<OrganizationMembershipSummary[]>([]);
  const [isInitializing, setIsInitializing] = useState(true);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const currentUserIdRef = useRef<string | null>(null);

  useEffect(() => {
    currentUserIdRef.current = user?.id ?? null;
    apiClient.setExpectedUserId(user?.id ?? null);
  }, [user]);

  const clearSessionState = useCallback((notice: string | null = null) => {
    apiClient.bumpAuthEpoch();
    apiClient.setAccessToken(null);
    apiClient.setExpectedUserId(null);
    currentUserIdRef.current = null;
    setUser(null);
    setOrganizations([]);
    setSessionNotice(notice);
  }, []);

  useEffect(() => {
    apiClient.setSessionExpiredHandler(() => {
      writeSessionHint(false);
      clearSessionState("Your session expired. Please sign in again.");
    });
    apiClient.setIdentityMismatchHandler(() => {
      clearSessionState(
        "Your session switched to a different account in another tab. Please sign in again.",
      );
    });
    return () => {
      apiClient.setSessionExpiredHandler(null);
      apiClient.setIdentityMismatchHandler(null);
    };
  }, [clearSessionState]);

  useEffect(() => {
    const unsubscribe = getDefaultAuthTabSync().subscribe((event) => {
      if (event.type === "logout") {
        writeSessionHint(false);
        clearSessionState("You were signed out in another tab.");
        return;
      }

      if (event.type === "login" || event.type === "account_switch") {
        const activeUserId = currentUserIdRef.current;
        if (activeUserId !== null && activeUserId !== event.userId) {
          // Account changed in another tab: drop stale user & org state immediately.
          clearSessionState(
            "Your active account changed in another tab. Please sign in again.",
          );
          return;
        }
        if (activeUserId === null) {
          // Signed in while this tab was logged out: safely restore via shared Web Lock.
          void apiClient
            .refreshSession()
            .then((session) => {
              writeSessionHint(true);
              setUser(session.user);
              setOrganizations(session.organizations);
              setSessionNotice(null);
            })
            .catch((err) => {
              const decision = classifyRestoreFailure(err);
              if (decision.clearHint) {
                writeSessionHint(false);
              }
              if (decision.notice) {
                setSessionNotice(decision.notice);
              }
            });
        }
      }
    });
    return unsubscribe;
  }, [clearSessionState]);

  useEffect(() => {
    let active = true;
    async function restoreSession() {
      // Skip calling POST /auth/refresh for first-time visitors without a session hint.
      if (!readSessionHint()) {
        if (active) {
          setIsInitializing(false);
        }
        return;
      }

      try {
        const session = await apiClient.refreshSession();
        if (!active) {
          return;
        }
        writeSessionHint(true);
        setUser(session.user);
        setOrganizations(session.organizations);
        setSessionNotice(null);
      } catch (err) {
        if (!active) {
          return;
        }
        const decision = classifyRestoreFailure(err);
        if (decision.clearHint) {
          writeSessionHint(false);
        }
        if (!decision.preserveState) {
          clearSessionState(decision.notice);
        }
      } finally {
        if (active) {
          setIsInitializing(false);
        }
      }
    }
    void restoreSession();
    return () => {
      active = false;
    };
  }, [clearSessionState]);

  const refreshProfile = useCallback(async () => {
    const profile = await apiClient.getMe();
    setUser(profile.user);
    setOrganizations(profile.organizations);
  }, []);

  const login = useCallback(async (payload: LoginPayload) => {
    const previousUserId = currentUserIdRef.current;
    const session = await apiClient.login(payload);
    writeSessionHint(true);
    setUser(session.user);
    setOrganizations(session.organizations);
    setSessionNotice(null);
    if (previousUserId !== null && previousUserId !== session.user.id) {
      getDefaultAuthTabSync().broadcast({ type: "account_switch", userId: session.user.id });
    } else {
      getDefaultAuthTabSync().broadcast({ type: "login", userId: session.user.id });
    }
  }, []);

  const register = useCallback(async (payload: RegisterPayload) => {
    const previousUserId = currentUserIdRef.current;
    const session = await apiClient.register(payload);
    writeSessionHint(true);
    setUser(session.user);
    setOrganizations(session.organizations);
    setSessionNotice(null);
    if (previousUserId !== null && previousUserId !== session.user.id) {
      getDefaultAuthTabSync().broadcast({ type: "account_switch", userId: session.user.id });
    } else {
      getDefaultAuthTabSync().broadcast({ type: "login", userId: session.user.id });
    }
  }, []);

  const logout = useCallback(async (): Promise<boolean> => {
    return performLogoutFlow({
      apiLogout: () => apiClient.logout(),
      clearHint: () => writeSessionHint(false),
      clearLocalState: () => clearSessionState(null),
      broadcastLogout: () => getDefaultAuthTabSync().broadcast({ type: "logout" }),
      setFailureNotice: (notice) => setSessionNotice(notice),
    });
  }, [clearSessionState]);

  const switchOrganization = useCallback(
    async (organizationId: string) => {
      await apiClient.switchOrganization(organizationId);
      await refreshProfile();
    },
    [refreshProfile],
  );

  const createOrganization = useCallback(
    async (name: string, slug?: string) => {
      await apiClient.createOrganization({ name, slug: slug?.trim() || undefined });
      await refreshProfile();
    },
    [refreshProfile],
  );

  const activeOrganization = useMemo(
    () => selectActiveOrganization(organizations, user?.active_organization_id ?? null),
    [organizations, user?.active_organization_id],
  );

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      organizations,
      activeOrganization,
      isInitializing,
      sessionNotice,
      clearSessionNotice: () => setSessionNotice(null),
      login,
      register,
      logout,
      refreshProfile,
      switchOrganization,
      createOrganization,
    }),
    [
      user,
      organizations,
      activeOrganization,
      isInitializing,
      sessionNotice,
      login,
      register,
      logout,
      refreshProfile,
      switchOrganization,
      createOrganization,
    ],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider.");
  }
  return ctx;
}
