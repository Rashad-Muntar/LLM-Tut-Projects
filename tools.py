ticket_price = {"london": "$799", "paris": "$899", "tokyo": "$1400", "berlin": "$499"}

def get_ticket_price(city):
    print(f"The ticket price to {city} is {ticket_price.get(city.lower(), 'not available')}.")
    price = ticket_price.get(city.lower(), "Unknown ticket price")
    return f"The ticket price to {city} is {price}."

get_ticket_price("London")