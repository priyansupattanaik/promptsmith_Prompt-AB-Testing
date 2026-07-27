"""Pydantic models for the e-commerce demo application."""

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, EmailStr, Field


class UserRole(str, Enum):
    """Roles available to application users."""

    CUSTOMER = "customer"
    ADMIN = "admin"
    SUPPORT = "support"


class User(BaseModel):
    """Represents a registered user in the system."""

    id: int = Field(..., description="Unique user identifier")
    email: EmailStr = Field(..., description="User email address")
    full_name: str = Field(..., min_length=1, max_length=120)
    role: UserRole = UserRole.CUSTOMER
    is_active: bool = True
    created_at: datetime = Field(default_factory=datetime.utcnow)

    class Config:
        json_schema_extra = {
            "example": {
                "id": 1,
                "email": "alice@example.com",
                "full_name": "Alice Smith",
                "role": "customer",
                "is_active": True,
            }
        }


class Product(BaseModel):
    """Catalog product available for purchase."""

    id: int
    sku: str = Field(..., min_length=3, max_length=32)
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    price_cents: int = Field(..., ge=0, description="Price in cents")
    stock: int = Field(default=0, ge=0)
    category: str = "general"
    is_available: bool = True


class OrderStatus(str, Enum):
    """Lifecycle states for an order."""

    PENDING = "pending"
    CONFIRMED = "confirmed"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class OrderItem(BaseModel):
    """A single line item within an order."""

    product_id: int
    quantity: int = Field(..., ge=1)
    unit_price_cents: int = Field(..., ge=0)

    @property
    def line_total_cents(self) -> int:
        """Compute total cost for this line item."""
        return self.quantity * self.unit_price_cents


class Order(BaseModel):
    """Customer order containing one or more products."""

    id: int
    user_id: int
    items: List[OrderItem]
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime = Field(default_factory=datetime.utcnow)
    notes: Optional[str] = None

    @property
    def total_cents(self) -> int:
        """Sum of all line-item totals."""
        return sum(item.line_total_cents for item in self.items)


class RegisterRequest(BaseModel):
    """Payload for user registration."""

    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=120)


class LoginRequest(BaseModel):
    """Payload for user authentication."""

    email: EmailStr
    password: str


class CreateOrderRequest(BaseModel):
    """Payload for placing a new order."""

    user_id: int
    items: List[OrderItem]
    notes: Optional[str] = None
