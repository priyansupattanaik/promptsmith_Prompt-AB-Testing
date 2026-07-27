"""FastAPI route handlers for the e-commerce demo API."""

from typing import List

from fastapi import APIRouter, HTTPException, status

from models import (
    CreateOrderRequest,
    LoginRequest,
    Order,
    Product,
    RegisterRequest,
    User,
)
from services.auth import UserService
from services.orders import OrderService

router = APIRouter(prefix="/api/v1", tags=["ecommerce"])

user_service = UserService()
order_service = OrderService(user_service)


@router.post("/auth/register", response_model=User, status_code=status.HTTP_201_CREATED)
def register_user(payload: RegisterRequest) -> User:
    """Register a new customer account.

    Validates email format and password strength before creating the user.
    """
    try:
        return user_service.register(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/auth/login", response_model=User)
def login_user(payload: LoginRequest) -> User:
    """Authenticate a user with email and password.

    Returns the User object on success; 401 on invalid credentials.
    """
    try:
        return user_service.authenticate_from_request(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc


@router.get("/users/{user_id}", response_model=User)
def get_user(user_id: int) -> User:
    """Fetch a user profile by id."""
    user = user_service.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@router.post("/orders", response_model=Order, status_code=status.HTTP_201_CREATED)
def create_order(payload: CreateOrderRequest) -> Order:
    """Place a new order for an existing user.

    Validates stock and decrements inventory on success.
    """
    try:
        return order_service.create_order(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/orders/{order_id}", response_model=Order)
def get_order(order_id: int) -> Order:
    """Retrieve a single order by id."""
    order = order_service.get_order(order_id)
    if order is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Order not found")
    return order


@router.get("/users/{user_id}/orders", response_model=List[Order])
def get_order_history(user_id: int) -> List[Order]:
    """Return order history for a user, newest first."""
    user = user_service.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return order_service.get_history(user_id)


@router.get("/products", response_model=List[Product])
def list_products(available_only: bool = True) -> List[Product]:
    """List products in the catalog."""
    return order_service.list_products(available_only=available_only)


@router.get("/products/{product_id}", response_model=Product)
def get_product(product_id: int) -> Product:
    """Fetch a single product by id."""
    product = order_service.get_product(product_id)
    if product is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")
    return product
