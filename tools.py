import json

ticket_price = {"london": "$799", "paris": "$899", "tokyo": "$1400", "berlin": "$499"}

def get_ticket_price(destination_city):
    print(f"The ticket price to {destination_city} is {ticket_price.get(destination_city.lower(), 'not available')}.")
    price = ticket_price.get(destination_city.lower(), "Unknown ticket price")
    return f"The ticket price to {destination_city} is {price}."

get_ticket_price("London")

price_function = {
    "name": "get_ticket_price",
    "description": "Get the price of a return ticket to the destination city.",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {
                "type": "string",
                "description": "The city that the customer wants to travel to",
            },
        },
        "required": ["destination_city"],
        "additionalProperties": False
    }
}

def handle_tool_call(message):
    response = []
    for tool_call in message.tool_call:
        if tool_call.function.name == "get_ticket_price":
            arguments = json.loads(tool_call.arguments)
            city = arguments.get("destination_city")
            price_details = get_ticket_price(city)
            response.append({"role": "tool", "content": price_details, "tool_call_id": tool_call.id})
    return response

tools = [{"type": "function", "function": get_ticket_price, "metadata": price_function}]