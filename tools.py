from langchain.tools import tool




orders = {
    1001: "Shipped",
    1002: "Processing",
    1003: "Delivered",
    1004: "Cancelled"
}




products = {
    "laptop": 799,
    "phone": 499,
    "headphones": 89,
    "keyboard": 45
}




@tool
def get_order_status(order_id: int) -> str:
    """Check the status of a customer order."""


    return orders.get(order_id, "Order not found")




@tool
def get_product_price(product: str) -> str:
    """Retrieve the price of a product."""


    price = products.get(product.lower())


    if price is None:
        return "Product not found"


    return f"£{price}"




@tool
def get_refund_policy() -> str:
    """Retrieve the company refund policy."""


    return "Customers can request a refund within 30 days."