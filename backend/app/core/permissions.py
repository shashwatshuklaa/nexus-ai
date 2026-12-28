"""Organization roles and explicit RBAC permission matrix."""

from enum import StrEnum


class OrganizationRole(StrEnum):
    """Supported roles within an organization."""

    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class Permission(StrEnum):
    """Organization-scoped authorization permissions."""

    ORG_READ = "org:read"
    ORG_UPDATE = "org:update"
    MEMBERS_READ = "members:read"
    MEMBERS_MANAGE = "members:manage"
    MEMBERS_REMOVE = "members:remove"
    ROLES_ASSIGN = "roles:assign"
    KNOWLEDGE_READ = "knowledge:read"
    KNOWLEDGE_WRITE = "knowledge:write"


ROLE_PERMISSIONS: dict[OrganizationRole, frozenset[Permission]] = {
    OrganizationRole.VIEWER: frozenset(
        {
            Permission.ORG_READ,
            Permission.MEMBERS_READ,
            Permission.KNOWLEDGE_READ,
        }
    ),
    OrganizationRole.MEMBER: frozenset(
        {
            Permission.ORG_READ,
            Permission.MEMBERS_READ,
            Permission.KNOWLEDGE_READ,
            Permission.KNOWLEDGE_WRITE,
        }
    ),
    OrganizationRole.ADMIN: frozenset(Permission),
}


def get_permissions_for_role(role: str | OrganizationRole) -> frozenset[Permission]:
    """Return the permission set granted by a role."""
    try:
        parsed = role if isinstance(role, OrganizationRole) else OrganizationRole(role)
    except ValueError:
        return frozenset()
    return ROLE_PERMISSIONS[parsed]


def role_has_permission(role: str | OrganizationRole, permission: Permission) -> bool:
    """Return True if the role grants the requested permission."""
    return permission in get_permissions_for_role(role)
