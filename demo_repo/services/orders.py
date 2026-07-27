"""Order management service for the e-commerce demo."""

from datetime import datetime
from typing import Dict, List, Optional

from models import CreateOrderRequest, Order, OrderItem, OrderStatus, Product
from services.auth import UserService


class OrderService:
    """Handles order creation, retrieval, and status updates.

    Depends on UserService for user validation and an in-memory product catalog.
    """

    def __init__(self, user_service: UserService) -> None:
        self._user_service = user_service
        self._orders: Dict[int, Order] = {}
        self._products: Dict[int, Product] = {}
        self._next_id: int = 1
        self._seed_products()

    def _seed_products(self) -> None:
        """Populate a small demo product catalog."""
        catalog = [
            Product(
                id=1,
                sku="WB-001",
                name="Wireless Earbuds",
                description="Bluetooth 5.2 earbuds with noise canceling",
                price_cents=4999,
                stock=100,
                category="electronics",
            ),
            Product(
                id=2,
                sku="KB-042",
                name="Mechanical Keyboard",
                description="RGB mechanical keyboard, blue switches",
                price_cents=8999,
                stock=50,
                category="electronics",
            ),
            Product(
                id=3,
                sku="MU-010",
                name="Ceramic Mug",
                description="12oz ceramic coffee mug",
                price_cents=1499,
                stock=200,
                category="home",
            ),
        ]
        for product in catalog:
            self._products[product.id] = product

    def create_order(self, request: CreateOrderRequest) -> Order:
        """Create a new order for a valid user.

        Validates user existence, product availability, and stock levels.
        Decrements stock for each ordered product.

        Args:
            request: CreateOrderRequest with user_id, items, and optional notes.

        Returns:
            The newly created Order in PENDING status.

        Raises:
            ValueError: If user is missing, product is invalid, or stock is low.
        """
        user = self._user_service.get_user_by_id(request.user_id)
        if user is None:
            raise ValueError(f"User not found: {request.user_id}")
        if not user.is_active:
            raise ValueError(f"User is inactive: {request.user_id}")

        if not request.items:
            raise ValueError("Order must contain at least one item")

        validated_items: List[OrderItem] = []
        for item in request.items:
            product = self._products.get(item.product_id)
            if product is None:
                raise ValueError(f"Product not found: {item.product_id}")
            if not product.is_available:
                raise ValueError(f"Product unavailable: {product.name}")
            if product.stock < item.quantity:
                raise ValueError(
                    f"Insufficient stock for {product.name}: "
                    f"requested {item.quantity}, available {product.stock}"
                )

            validated_items.append(
                OrderItem(
                    product_id=item.product_id,
                    quantity=item.quantity,
                    unit_price_cents=product.price_cents,
                )
            )

        for item in validated_items:
            product = self._products[item.product_id]
            product.stock -= item.quantity

        order = Order(
            id=self._next_id,
            user_id=request.user_id,
            items=validated_items,
            status=OrderStatus.PENDING,
            created_at=datetime.utcnow(),
            notes=request.notes,
        )
        self._orders[order.id] = order
        self._next_id += 1
        return order

    def get_order(self, order_id: int) -> Optional[Order]:
        """Retrieve a single order by id.

        Args:
            order_id: Unique order identifier.

        Returns:
            Order if found, otherwise None.
        """
        return self._orders.get(order_id)

    def get_history(self, user_id: int) -> List[Order]:
        """Return all orders for a user, newest first.

        Args:
            user_id: Owner of the orders.

        Returns:
            List of Order objects sorted by created_at descending.
        """
        user_orders = [
            order for order in self._orders.values() if order.user_id == user_id
        ]
        return sorted(user_orders, key=lambda o: o.created_at, reverse=True)

    def update_status(self, order_id: int, status: OrderStatus) -> Order:
        """Update the lifecycle status of an order.

        Args:
            order_id: Order to update.
            status: New OrderStatus value.

        Returns:
            Updated Order object.

        Raises:
            ValueError: If order does not exist or transition is invalid.
        """
        order = self._orders.get(order_id)
        if order is None:
            raise ValueError(f"Order not found: {order_id}")

        if order.status == OrderStatus.CANCELLED:
            raise ValueError("Cannot update a cancelled order")
        if order.status == OrderStatus.DELIVERED and status != OrderStatus.DELIVERED:
            raise ValueError("Delivered orders cannot change status")

        order.status = status
        return order

    def cancel_order(self, order_id: int) -> Order:
        """Cancel an order and restock products when still PENDING/CONFIRMED.

        Args:
            order_id: Order to cancel.

        Returns:
            Cancelled Order object.

        Raises:
            ValueError: If order cannot be cancelled.
        """
        order = self._orders.get(order_id)
        if order is None:
            raise ValueError(f"Order not found: {order_id}")

        if order.status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED):
            raise ValueError(f"Cannot cancel order in status: {order.status}")

        if order.status != OrderStatus.CANCELLED:
            for item in order.items:
                product = self._products.get(item.product_id)
                if product is not None:
                    product.stock += item.quantity
            order.status = OrderStatus.CANCELLED

        return order

    def get_product(self, product_id: int) -> Optional[Product]:
        """Look up a product by id.

        Args:
            product_id: Unique product identifier.

        Returns:
            Product if found, otherwise None.
        """
        return self._products.get(product_id)

    def list_products(self, available_only: bool = True) -> List[Product]:
        """List catalog products.

        Args:
            available_only: When True, exclude unavailable items.

        Returns:
            List of Product objects.
        """
        products = list(self._products.values())
        if available_only:
            products = [p for p in products if p.is_available and p.stock > 0]
        return products
