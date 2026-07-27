"""Authentication and user management service."""

from datetime import datetime
from typing import Dict, Optional

from models import LoginRequest, RegisterRequest, User, UserRole
from utils.validators import validate_email, validate_password_strength


class UserService:
    """Manages user registration, authentication, and lookup.

    In this demo the store is an in-memory dict. Production code would
    use a database repository instead.
    """

    def __init__(self) -> None:
        self._users: Dict[str, User] = {}
        self._passwords: Dict[str, str] = {}
        self._next_id: int = 1

    def register(self, request: RegisterRequest) -> User:
        """Register a new user after validating email and password.

        Args:
            request: Registration payload with email, password, and full name.

        Returns:
            The newly created User object.

        Raises:
            ValueError: If email is invalid, password is weak, or email exists.
        """
        if not validate_email(request.email):
            raise ValueError(f"Invalid email format: {request.email}")

        strength = validate_password_strength(request.password)
        if not strength["is_valid"]:
            raise ValueError(
                f"Password too weak: {', '.join(strength['issues'])}"
            )

        email_key = request.email.lower()
        if email_key in self._users:
            raise ValueError(f"User already exists: {request.email}")

        user = User(
            id=self._next_id,
            email=request.email,
            full_name=request.full_name,
            role=UserRole.CUSTOMER,
            is_active=True,
            created_at=datetime.utcnow(),
        )
        self._users[email_key] = user
        self._passwords[email_key] = request.password  # demo only; hash in prod
        self._next_id += 1
        return user

    def authenticate(self, email: str, password: str) -> User:
        """Validate credentials and return the user object.

        Args:
            email: User email address.
            password: Plain-text password (demo only).

        Returns:
            Authenticated User if credentials match.

        Raises:
            ValueError: If credentials are invalid or user is inactive.
        """
        email_key = email.lower()
        user = self._users.get(email_key)
        if user is None:
            raise ValueError("Invalid email or password")

        if not user.is_active:
            raise ValueError("User account is inactive")

        stored = self._passwords.get(email_key)
        if stored is None or stored != password:
            raise ValueError("Invalid email or password")

        return user

    def authenticate_from_request(self, request: LoginRequest) -> User:
        """Authenticate using a LoginRequest model.

        Args:
            request: Login payload with email and password.

        Returns:
            Authenticated User object.
        """
        return self.authenticate(request.email, request.password)

    def get_user_by_id(self, user_id: int) -> Optional[User]:
        """Look up a user by numeric id.

        Args:
            user_id: Unique user identifier.

        Returns:
            User if found, otherwise None.
        """
        for user in self._users.values():
            if user.id == user_id:
                return user
        return None

    def get_user_by_email(self, email: str) -> Optional[User]:
        """Look up a user by email address.

        Args:
            email: Email to search for.

        Returns:
            User if found, otherwise None.
        """
        return self._users.get(email.lower())

    def deactivate_user(self, user_id: int) -> User:
        """Mark a user as inactive (soft delete).

        Args:
            user_id: Id of the user to deactivate.

        Returns:
            Updated User object.

        Raises:
            ValueError: If user does not exist.
        """
        user = self.get_user_by_id(user_id)
        if user is None:
            raise ValueError(f"User not found: {user_id}")
        user.is_active = False
        return user
