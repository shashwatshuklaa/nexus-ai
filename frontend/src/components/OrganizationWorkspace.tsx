import { useCallback, useEffect, useState, type FormEvent } from "react";

import { apiClient, ApiClientError } from "../api/client.ts";
import { useAuth } from "../context/AuthContext.tsx";
import { canReactivateMember, hasOrganizationPermission } from "../state/authHelpers.ts";
import type {
  InvitationSummaryResponse,
  OrganizationMemberResponse,
  OrganizationRole,
  PendingUserInvitationResponse,
} from "../types/api.ts";

export function OrganizationWorkspace() {
  const {
    organizations,
    activeOrganization,
    switchOrganization,
    createOrganization,
    refreshProfile,
    user,
  } = useAuth();

  const [members, setMembers] = useState<OrganizationMemberResponse[]>([]);
  const [membersLoading, setMembersLoading] = useState(false);
  const [membersError, setMembersError] = useState<string | null>(null);

  const [invitations, setInvitations] = useState<InvitationSummaryResponse[]>([]);
  const [myInvitations, setMyInvitations] = useState<PendingUserInvitationResponse[]>([]);
  const [devInvitationToken, setDevInvitationToken] = useState<string | null>(null);

  const [acceptToken, setAcceptToken] = useState("");
  const [acceptBusy, setAcceptBusy] = useState(false);
  const [acceptError, setAcceptError] = useState<string | null>(null);
  const [acceptNotice, setAcceptNotice] = useState<string | null>(null);

  const [newOrgName, setNewOrgName] = useState("");
  const [orgBusy, setOrgBusy] = useState(false);
  const [orgError, setOrgError] = useState<string | null>(null);

  const [inviteEmail, setInviteEmail] = useState("");
  const [inviteRole, setInviteRole] = useState<OrganizationRole>("member");
  const [memberBusy, setMemberBusy] = useState(false);
  const [memberNotice, setMemberNotice] = useState<string | null>(null);

  const canManageMembers = hasOrganizationPermission(activeOrganization, "members:manage");
  const canAssignRoles = hasOrganizationPermission(activeOrganization, "roles:assign");
  const canRemoveMembers = hasOrganizationPermission(activeOrganization, "members:remove");

  const loadMyInvitations = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await apiClient.listMyInvitations(signal);
      if (!signal?.aborted) {
        setMyInvitations(data);
      }
    } catch {
      if (!signal?.aborted) {
        setMyInvitations([]);
      }
    }
  }, []);

  const loadMembers = useCallback(async (orgId: string, signal?: AbortSignal) => {
    setMembersLoading(true);
    setMembersError(null);
    try {
      const data = await apiClient.listOrganizationMembers(orgId, signal);
      if (!signal?.aborted) {
        setMembers(data);
      }
    } catch (err) {
      if (!signal?.aborted) {
        setMembers([]);
        setMembersError(
          err instanceof ApiClientError ? err.message : "Failed to load members.",
        );
      }
    } finally {
      if (!signal?.aborted) {
        setMembersLoading(false);
      }
    }
  }, []);

  const loadOrgInvitations = useCallback(
    async (orgId: string, signal?: AbortSignal) => {
      if (!canManageMembers) {
        setInvitations([]);
        return;
      }
      try {
        const data = await apiClient.listOrganizationInvitations(orgId, signal);
        if (!signal?.aborted) {
          setInvitations(data);
        }
      } catch {
        if (!signal?.aborted) {
          setInvitations([]);
        }
      }
    },
    [canManageMembers],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadMyInvitations(controller.signal);
    return () => controller.abort();
  }, [user?.id, loadMyInvitations]);

  useEffect(() => {
    setDevInvitationToken(null);
    if (!activeOrganization) {
      setMembers([]);
      setInvitations([]);
      return;
    }
    const controller = new AbortController();
    void loadMembers(activeOrganization.organization_id, controller.signal);
    void loadOrgInvitations(activeOrganization.organization_id, controller.signal);
    return () => controller.abort();
  }, [activeOrganization, loadMembers, loadOrgInvitations]);

  async function handleSwitch(orgId: string) {
    if (!orgId || orgId === activeOrganization?.organization_id) {
      return;
    }
    setOrgBusy(true);
    setOrgError(null);
    setMemberNotice(null);
    setDevInvitationToken(null);
    try {
      await switchOrganization(orgId);
    } catch (err) {
      setOrgError(err instanceof ApiClientError ? err.message : "Failed to switch organization.");
    } finally {
      setOrgBusy(false);
    }
  }

  async function handleCreateOrg(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const cleaned = newOrgName.trim();
    if (cleaned.length < 2) {
      setOrgError("Organization name must be at least 2 characters.");
      return;
    }
    setOrgBusy(true);
    setOrgError(null);
    try {
      await createOrganization(cleaned);
      setNewOrgName("");
    } catch (err) {
      setOrgError(err instanceof ApiClientError ? err.message : "Failed to create organization.");
    } finally {
      setOrgBusy(false);
    }
  }

  async function handleInviteMember(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!activeOrganization) {
      return;
    }
    const cleanedEmail = inviteEmail.trim();
    if (!cleanedEmail) {
      setMembersError("Enter an email address to invite.");
      return;
    }
    setMemberBusy(true);
    setMembersError(null);
    setMemberNotice(null);
    setDevInvitationToken(null);
    try {
      const created = await apiClient.createOrganizationInvitation(
        activeOrganization.organization_id,
        {
          email: cleanedEmail,
          role: inviteRole,
        },
      );
      setInviteEmail("");
      setMemberNotice(
        `Invitation created for ${cleanedEmail} (${inviteRole}). Access is granted only after acceptance.`,
      );
      if (created.invitation_token) {
        setDevInvitationToken(created.invitation_token);
      }
      await loadOrgInvitations(activeOrganization.organization_id);
      await loadMyInvitations();
    } catch (err) {
      setMembersError(
        err instanceof ApiClientError ? err.message : "Failed to create invitation.",
      );
    } finally {
      setMemberBusy(false);
    }
  }

  async function handleRevokeInvitation(invitationId: string) {
    if (!activeOrganization) {
      return;
    }
    setMemberBusy(true);
    setMembersError(null);
    setMemberNotice(null);
    try {
      await apiClient.revokeOrganizationInvitation(
        activeOrganization.organization_id,
        invitationId,
      );
      setMemberNotice("Invitation revoked.");
      setDevInvitationToken(null);
      await loadOrgInvitations(activeOrganization.organization_id);
      await loadMyInvitations();
    } catch (err) {
      setMembersError(
        err instanceof ApiClientError ? err.message : "Failed to revoke invitation.",
      );
    } finally {
      setMemberBusy(false);
    }
  }

  async function handleAcceptInvitation(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const cleaned = acceptToken.trim();
    if (!cleaned) {
      setAcceptError("Paste your invitation token to accept.");
      return;
    }
    setAcceptBusy(true);
    setAcceptError(null);
    setAcceptNotice(null);
    try {
      const result = await apiClient.acceptInvitation(cleaned);
      setAcceptToken("");
      setAcceptNotice(
        `Joined ${result.organization.name} as ${result.organization.role}.`,
      );
      await refreshProfile();
      await loadMyInvitations();
    } catch (err) {
      setAcceptError(
        err instanceof ApiClientError ? err.message : "Failed to accept invitation.",
      );
    } finally {
      setAcceptBusy(false);
    }
  }

  async function handleRoleChange(membershipId: string, role: OrganizationRole) {
    if (!activeOrganization) {
      return;
    }
    setMemberBusy(true);
    setMembersError(null);
    setMemberNotice(null);
    try {
      await apiClient.updateOrganizationMember(activeOrganization.organization_id, membershipId, {
        role,
      });
      await loadMembers(activeOrganization.organization_id);
    } catch (err) {
      setMembersError(err instanceof ApiClientError ? err.message : "Failed to update role.");
    } finally {
      setMemberBusy(false);
    }
  }

  async function handleReactivateMember(membershipId: string) {
    if (!activeOrganization) {
      return;
    }
    setMemberBusy(true);
    setMembersError(null);
    setMemberNotice(null);
    try {
      await apiClient.updateOrganizationMember(activeOrganization.organization_id, membershipId, {
        status: "active",
      });
      setMemberNotice("Member reactivated.");
      await loadMembers(activeOrganization.organization_id);
    } catch (err) {
      setMembersError(
        err instanceof ApiClientError ? err.message : "Failed to reactivate member.",
      );
    } finally {
      setMemberBusy(false);
    }
  }

  async function handleRemoveMember(membershipId: string) {
    if (!activeOrganization) {
      return;
    }
    setMemberBusy(true);
    setMembersError(null);
    setMemberNotice(null);
    try {
      await apiClient.removeOrganizationMember(activeOrganization.organization_id, membershipId);
      await loadMembers(activeOrganization.organization_id);
    } catch (err) {
      setMembersError(err instanceof ApiClientError ? err.message : "Failed to remove member.");
    } finally {
      setMemberBusy(false);
    }
  }

  const pendingOrgInvitations = invitations.filter((inv) => inv.status === "pending");

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-slate-900/70 p-6 shadow-xl shadow-slate-950/40 backdrop-blur-sm">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-800/80 pb-4">
        <div>
          <h2 className="text-base font-semibold text-white">Organization Workspace</h2>
          <p className="mt-1 text-sm text-slate-400">
            Active tenant scope, role-based permissions, invitations, and membership directory
          </p>
        </div>

        {activeOrganization && (
          <span className="inline-flex items-center gap-2 rounded-full border border-indigo-500/30 bg-indigo-500/10 px-3 py-1 text-xs font-medium capitalize text-indigo-300">
            Role: {activeOrganization.role}
          </span>
        )}
      </div>

      {orgError && (
        <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
          {orgError}
        </div>
      )}

      <div className="mt-5 grid gap-6 lg:grid-cols-2">
        <div className="space-y-4">
          <div>
            <label
              htmlFor="org-selector"
              className="mb-1.5 block text-xs font-medium text-slate-300"
            >
              Active Organization ({organizations.length})
            </label>
            {organizations.length > 0 ? (
              <select
                id="org-selector"
                value={activeOrganization?.organization_id ?? ""}
                disabled={orgBusy}
                onChange={(e) => void handleSwitch(e.target.value)}
                className="w-full rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-sm text-white outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60"
              >
                {organizations.map((org) => (
                  <option key={org.organization_id} value={org.organization_id}>
                    {org.name} ({org.slug}) — {org.role}
                  </option>
                ))}
              </select>
            ) : (
              <p className="rounded-xl border border-slate-800/80 bg-slate-950/50 px-3.5 py-2.5 text-xs text-slate-400">
                You are not a member of any organization yet. Create one below or accept an
                invitation.
              </p>
            )}
          </div>

          <form onSubmit={(event) => void handleCreateOrg(event)} className="space-y-2.5">
            <label htmlFor="new-org-name" className="block text-xs font-medium text-slate-300">
              Create Organization
            </label>
            <div className="flex gap-2">
              <input
                id="new-org-name"
                type="text"
                value={newOrgName}
                onChange={(e) => setNewOrgName(e.target.value)}
                placeholder="New workspace name"
                className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2 text-sm text-white placeholder-slate-500 outline-none transition focus:border-indigo-500"
              />
              <button
                type="submit"
                disabled={orgBusy}
                className="shrink-0 cursor-pointer rounded-xl bg-indigo-600 px-4 py-2 text-xs font-medium text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-60"
              >
                Create
              </button>
            </div>
          </form>

          {activeOrganization && (
            <div className="rounded-xl border border-slate-800/80 bg-slate-950/40 p-3.5">
              <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                Granted Permissions
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {activeOrganization.permissions.map((perm) => (
                  <span
                    key={perm}
                    className="rounded-md border border-slate-700/80 bg-slate-900 px-2 py-0.5 font-mono text-[11px] text-slate-300"
                  >
                    {perm}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-2.5 rounded-xl border border-slate-800/80 bg-slate-950/40 p-3.5">
            <p className="text-xs font-medium text-slate-300">
              Accept Organization Invitation
            </p>
            {myInvitations.length > 0 && (
              <ul className="space-y-1.5 text-[11px] text-slate-400">
                {myInvitations.map((inv) => (
                  <li
                    key={inv.id}
                    className="flex items-center justify-between gap-2 rounded-lg border border-indigo-500/20 bg-indigo-500/5 px-2.5 py-1.5"
                  >
                    <span>
                      <span className="font-medium text-slate-200">{inv.organization_name}</span>{" "}
                      ({inv.role})
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {inv.organization_slug}
                    </span>
                  </li>
                ))}
              </ul>
            )}
            {acceptNotice && (
              <p className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-xs text-emerald-200">
                {acceptNotice}
              </p>
            )}
            {acceptError && (
              <p className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-200">
                {acceptError}
              </p>
            )}
            <form onSubmit={(event) => void handleAcceptInvitation(event)} className="flex gap-2">
              <input
                type="text"
                value={acceptToken}
                onChange={(e) => setAcceptToken(e.target.value)}
                placeholder="Paste single-use invitation token"
                aria-label="Invitation token"
                className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 font-mono text-xs text-white placeholder-slate-500 outline-none focus:border-indigo-500"
              />
              <button
                type="submit"
                disabled={acceptBusy}
                className="shrink-0 cursor-pointer rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-60"
              >
                Accept
              </button>
            </form>
          </div>
        </div>

        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-medium text-slate-300">
              Members {activeOrganization ? `(${members.length})` : ""}
            </h3>
            {activeOrganization && (
              <span className="font-mono text-[11px] text-slate-500">
                {activeOrganization.slug}
              </span>
            )}
          </div>

          {memberNotice && (
            <p className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
              {memberNotice}
            </p>
          )}

          {devInvitationToken && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
              <p className="font-medium">Development-only invitation token (shown once):</p>
              <p className="mt-1 break-all font-mono text-[11px] text-amber-100">
                {devInvitationToken}
              </p>
            </div>
          )}

          {membersError && (
            <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {membersError}
            </p>
          )}

          {canManageMembers && activeOrganization && (
            <form
              onSubmit={(event) => void handleInviteMember(event)}
              className="flex flex-wrap gap-2"
            >
              <input
                type="email"
                required
                value={inviteEmail}
                onChange={(e) => setInviteEmail(e.target.value)}
                placeholder="colleague@company.com"
                className="min-w-0 flex-1 rounded-xl border border-slate-700/80 bg-slate-950/70 px-3 py-2 text-xs text-white placeholder-slate-500 outline-none focus:border-indigo-500"
              />
              <select
                value={inviteRole}
                onChange={(e) => setInviteRole(e.target.value as OrganizationRole)}
                aria-label="Invited member role"
                className="rounded-xl border border-slate-700/80 bg-slate-950/70 px-2.5 py-2 text-xs text-slate-200 outline-none focus:border-indigo-500"
              >
                <option value="viewer">viewer</option>
                <option value="member">member</option>
                <option value="admin">admin</option>
              </select>
              <button
                type="submit"
                disabled={memberBusy}
                className="cursor-pointer rounded-xl border border-indigo-500/40 bg-indigo-500/15 px-3 py-2 text-xs font-medium text-indigo-200 transition hover:bg-indigo-500/25 disabled:opacity-60"
              >
                Invite
              </button>
            </form>
          )}

          {membersLoading ? (
            <p className="text-xs text-slate-400">Loading organization members...</p>
          ) : activeOrganization && members.length > 0 ? (
            <ul className="divide-y divide-slate-800/80 overflow-hidden rounded-xl border border-slate-800/80 bg-slate-950/40">
              {members.map((member) => {
                const isSelf = member.user_id === user?.id;
                const isSuspended = member.status === "suspended";
                const showReactivate = canReactivateMember(activeOrganization, member);
                return (
                  <li
                    key={member.membership_id}
                    className={`flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-xs ${
                      isSuspended ? "bg-amber-500/5" : ""
                    }`}
                  >
                    <div className="min-w-0">
                      <p className="flex flex-wrap items-center gap-1.5 truncate font-medium text-slate-100">
                        <span className={isSuspended ? "text-slate-300" : ""}>{member.name}</span>
                        {isSelf && <span className="text-[10px] text-indigo-300">(you)</span>}
                        {isSuspended && (
                          <span className="rounded-md border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide text-amber-300">
                            Suspended
                          </span>
                        )}
                      </p>
                      <p className="truncate text-slate-500">{member.email}</p>
                    </div>

                    <div className="flex items-center gap-2">
                      {showReactivate && (
                        <button
                          type="button"
                          disabled={memberBusy}
                          onClick={() => void handleReactivateMember(member.membership_id)}
                          className="cursor-pointer rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 text-[11px] font-medium text-emerald-300 transition hover:bg-emerald-500/20 disabled:opacity-50"
                        >
                          Reactivate
                        </button>
                      )}

                      {canAssignRoles ? (
                        <select
                          value={member.role}
                          disabled={memberBusy}
                          aria-label={`Role for ${member.email}`}
                          onChange={(e) =>
                            void handleRoleChange(
                              member.membership_id,
                              e.target.value as OrganizationRole,
                            )
                          }
                          className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-200"
                        >
                          <option value="viewer">viewer</option>
                          <option value="member">member</option>
                          <option value="admin">admin</option>
                        </select>
                      ) : (
                        <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] capitalize text-slate-300">
                          {member.role}
                        </span>
                      )}

                      {canRemoveMembers && (
                        <button
                          type="button"
                          disabled={memberBusy}
                          onClick={() => void handleRemoveMember(member.membership_id)}
                          className="cursor-pointer rounded-lg border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                        >
                          Remove
                        </button>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="text-xs text-slate-500">
              Select or create an organization to view its members.
            </p>
          )}

          {canManageMembers && pendingOrgInvitations.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs font-medium text-slate-300">
                Pending Invitations ({pendingOrgInvitations.length})
              </p>
              <ul className="divide-y divide-slate-800/80 overflow-hidden rounded-xl border border-slate-800/80 bg-slate-950/40">
                {pendingOrgInvitations.map((inv) => (
                  <li
                    key={inv.id}
                    className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2 text-xs"
                  >
                    <div className="min-w-0">
                      <p className="truncate text-slate-200">{inv.email}</p>
                      <p className="text-[11px] text-slate-500">
                        Role: <span className="capitalize">{inv.role}</span> · pending consent
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={memberBusy}
                      onClick={() => void handleRevokeInvitation(inv.id)}
                      className="cursor-pointer rounded-lg border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[11px] text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                    >
                      Revoke
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
