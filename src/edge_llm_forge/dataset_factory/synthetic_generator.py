"""Generate synthetic automotive conversation data."""

from __future__ import annotations

import random
from typing import Any

from edge_llm_forge.config import SyntheticDomain


class SyntheticGenerator:
    """Generates synthetic automotive conversations."""

    def __init__(self, seed: int = 42):
        """Initialize generator with random seed.

        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        self.rng = random.Random(seed)

    def generate(self, domains: list[SyntheticDomain], n_per_domain: int = 50) -> list[dict]:
        """Generate synthetic conversations.

        Args:
            domains: List of domains to generate data for
            n_per_domain: Number of samples per domain

        Returns:
            List of conversation dicts with keys: instruction, input, output, domain, metadata
        """
        samples = []

        for domain in domains:
            domain_samples = self._generate_domain(domain, n_per_domain)
            samples.extend(domain_samples)

        return samples

    def _generate_domain(self, domain: SyntheticDomain, n: int) -> list[dict]:
        """Generate samples for a specific domain.

        Args:
            domain: Domain to generate for
            n: Number of samples to generate

        Returns:
            List of conversation dicts
        """
        templates = self._get_templates(domain)
        samples = []

        for _ in range(n):
            template = self.rng.choice(templates)
            sample = self._fill_template(template, domain)
            samples.append(sample)

        return samples

    def _get_templates(self, domain: SyntheticDomain) -> list[dict[str, Any]]:
        """Get instruction/response templates for domain.

        Args:
            domain: Domain to get templates for

        Returns:
            List of template dicts
        """
        if domain == SyntheticDomain.NAVIGATION:
            return [
                {
                    "instruction": "Navigate to {destination}",
                    "responses": [
                        "Calculating route to {destination}. ETA: {eta} minutes. Distance: {distance} km.",
                        "Starting navigation to {destination}. The fastest route will take {eta} minutes via {route}.",
                        "Route to {destination} found. {distance} km, approximately {eta} minutes.",
                    ],
                },
                {
                    "instruction": "How far is {destination}?",
                    "responses": [
                        "{destination} is {distance} km away, about {eta} minutes by car.",
                        "The distance to {destination} is {distance} km. Travel time: {eta} minutes.",
                        "{destination} is located {distance} km from your current position.",
                    ],
                },
                {
                    "instruction": "Find the nearest {poi_type}",
                    "responses": [
                        "I found {count} {poi_type} nearby. The closest is {name} at {distance} km.",
                        "The nearest {poi_type} is {name}, located {distance} km away.",
                        "There are {count} {poi_type} in the area. {name} is the closest at {distance} km.",
                    ],
                },
                {
                    "instruction": "What's the fastest route to {destination}?",
                    "responses": [
                        "The fastest route to {destination} is via {route}, taking {eta} minutes.",
                        "I recommend taking {route} to {destination}. ETA: {eta} minutes.",
                        "Route via {route} is the fastest option, {eta} minutes to {destination}.",
                    ],
                },
                {
                    "instruction": "Avoid {road_type} on the way to {destination}",
                    "responses": [
                        "Route updated to avoid {road_type}. New ETA: {eta} minutes.",
                        "Recalculating without {road_type}. Your new route will take {eta} minutes.",
                        "Alternative route found avoiding {road_type}, adding {extra} minutes to your trip.",
                    ],
                },
                {
                    "instruction": "How long until I arrive?",
                    "responses": [
                        "You will arrive in {eta} minutes at the current speed.",
                        "ETA is {eta} minutes. You're {distance} km from your destination.",
                        "Estimated arrival time is {eta} minutes from now.",
                    ],
                },
                {
                    "instruction": "Show me alternative routes",
                    "responses": [
                        "I found {count} alternative routes. Route 1 via {route}: {eta} minutes.",
                        "Here are {count} alternative options. The scenic route via {route} takes {eta} minutes.",
                        "Alternative routes available: Option 1 via {route} ({eta} min), Option 2 via {route2} ({eta2} min).",
                    ],
                },
                {
                    "instruction": "Is there traffic on {road_name}?",
                    "responses": [
                        "{road_name} has {traffic_level} traffic. Expected delay: {delay} minutes.",
                        "Current traffic on {road_name} is {traffic_level}. Consider alternative routes.",
                        "Yes, {road_name} shows {traffic_level} traffic conditions right now.",
                    ],
                },
                {
                    "instruction": "Set {destination} as my home address",
                    "responses": [
                        "Home address set to {destination}.",
                        "{destination} saved as your home location.",
                        "I've updated your home address to {destination}.",
                    ],
                },
                {
                    "instruction": "Navigate to my last destination",
                    "responses": [
                        "Navigating back to {destination}. ETA: {eta} minutes.",
                        "Starting route to your previous destination: {destination}.",
                        "Routing to {destination}, your last visited location.",
                    ],
                },
                {
                    "instruction": "Where am I right now?",
                    "responses": [
                        "You are currently at {location}, {city}.",
                        "Your location: {location}, approximately {distance} km from {landmark}.",
                        "You're on {location} in {city}.",
                    ],
                },
                {
                    "instruction": "Find parking near {destination}",
                    "responses": [
                        "I found {count} parking options near {destination}. {name} has availability.",
                        "Parking garage {name} is {distance} km from {destination} with spaces available.",
                        "There are {count} parking locations nearby. The closest is {name}.",
                    ],
                },
                {
                    "instruction": "What's the speed limit here?",
                    "responses": [
                        "The current speed limit is {speed} km/h.",
                        "You're in a {speed} km/h zone.",
                        "Speed limit: {speed} km/h on this road.",
                    ],
                },
                {
                    "instruction": "Alert me at the next rest stop",
                    "responses": [
                        "I'll notify you when approaching the next rest stop in {distance} km.",
                        "Alert set. The next rest area is {distance} km ahead.",
                        "I'll remind you in {eta} minutes when we reach the rest stop.",
                    ],
                },
                {
                    "instruction": "Navigate to {destination} via {waypoint}",
                    "responses": [
                        "Route set to {destination} with stop at {waypoint}. Total time: {eta} minutes.",
                        "Calculating route through {waypoint} to {destination}. ETA: {eta} minutes.",
                        "Multi-stop route created: {waypoint}, then {destination}. Duration: {eta} minutes.",
                    ],
                },
            ]

        elif domain == SyntheticDomain.CLIMATE:
            return [
                {
                    "instruction": "Set temperature to {temp} degrees",
                    "responses": [
                        "Temperature set to {temp}°C. The cabin will reach target temperature in {time} minutes.",
                        "Climate control adjusted to {temp}°C.",
                        "Setting temperature to {temp}°C. Current cabin temperature: {current_temp}°C.",
                    ],
                },
                {
                    "instruction": "Turn on seat heating",
                    "responses": [
                        "Seat heating activated for the driver seat. Level: {level}.",
                        "Driver seat heating is now on at level {level}.",
                        "Seat heating enabled. It will warm up in approximately {time} minutes.",
                    ],
                },
                {
                    "instruction": "Turn on the AC",
                    "responses": [
                        "Air conditioning activated. Set to {temp}°C.",
                        "AC is now running. Target temperature: {temp}°C.",
                        "Air conditioning turned on at auto mode.",
                    ],
                },
                {
                    "instruction": "Set fan speed to {level}",
                    "responses": [
                        "Fan speed set to level {level}.",
                        "Adjusting fan to level {level} of 7.",
                        "Fan speed increased to level {level}.",
                    ],
                },
                {
                    "instruction": "Enable auto climate",
                    "responses": [
                        "Auto climate control enabled. Target: {temp}°C.",
                        "Switching to automatic climate mode at {temp}°C.",
                        "Auto climate activated. The system will maintain optimal temperature.",
                    ],
                },
                {
                    "instruction": "Turn off the heater",
                    "responses": [
                        "Heater turned off. Climate control set to fan only.",
                        "Heating system deactivated.",
                        "Heater off. Would you like to adjust the fan speed?",
                    ],
                },
                {
                    "instruction": "Set driver zone to {temp} degrees",
                    "responses": [
                        "Driver zone temperature set to {temp}°C.",
                        "Adjusting driver side climate to {temp}°C.",
                        "Driver zone: {temp}°C. Passenger zone remains at {passenger_temp}°C.",
                    ],
                },
                {
                    "instruction": "Set passenger zone to {temp} degrees",
                    "responses": [
                        "Passenger zone set to {temp}°C.",
                        "Adjusting passenger side temperature to {temp}°C.",
                        "Passenger zone: {temp}°C. Driver zone: {driver_temp}°C.",
                    ],
                },
                {
                    "instruction": "Turn on rear window defogger",
                    "responses": [
                        "Rear window defogger activated. It will clear in approximately {time} minutes.",
                        "Defogger on. Rear window heating engaged.",
                        "Rear defogger enabled at maximum power.",
                    ],
                },
                {
                    "instruction": "Activate air purifier",
                    "responses": [
                        "Air purification system activated. Mode: {mode}.",
                        "Air purifier running at {level} intensity.",
                        "Cabin air filter system enabled. Current air quality: {quality}.",
                    ],
                },
                {
                    "instruction": "Set ventilation to {mode}",
                    "responses": [
                        "Ventilation mode set to {mode}.",
                        "Switching air distribution to {mode} mode.",
                        "Ventilation adjusted: {mode} mode active.",
                    ],
                },
                {
                    "instruction": "Turn on steering wheel heating",
                    "responses": [
                        "Steering wheel heating activated. Level: {level}.",
                        "Heated steering wheel is now on.",
                        "Steering wheel heater enabled. It will warm up in {time} minutes.",
                    ],
                },
                {
                    "instruction": "What's the cabin temperature?",
                    "responses": [
                        "Current cabin temperature is {temp}°C.",
                        "The cabin is at {temp}°C. Outside temperature: {outside_temp}°C.",
                        "Interior temperature: {temp}°C, humidity: {humidity}%.",
                    ],
                },
                {
                    "instruction": "Cool down the car",
                    "responses": [
                        "Activating maximum cooling. AC set to {temp}°C, fan at highest speed.",
                        "Cooling initiated. Opening vents and setting AC to {temp}°C.",
                        "Engaging rapid cooling mode. Current: {current_temp}°C, target: {temp}°C.",
                    ],
                },
                {
                    "instruction": "Set climate to eco mode",
                    "responses": [
                        "Climate control switched to eco mode. Efficiency optimized.",
                        "Eco climate mode active. This may take slightly longer to reach target temperature.",
                        "Eco mode enabled. Energy consumption reduced by approximately {percent}%.",
                    ],
                },
            ]

        elif domain == SyntheticDomain.MEDIA:
            return [
                {
                    "instruction": "Play {song_name}",
                    "responses": [
                        "Now playing '{song_name}' by {artist}.",
                        "Playing '{song_name}' from your library.",
                        "'{song_name}' by {artist} is now playing.",
                    ],
                },
                {
                    "instruction": "Play my {playlist_name} playlist",
                    "responses": [
                        "Playing your '{playlist_name}' playlist. {count} songs, starting with '{song_name}'.",
                        "Now shuffling your '{playlist_name}' playlist.",
                        "'{playlist_name}' playlist started. First track: '{song_name}' by {artist}.",
                    ],
                },
                {
                    "instruction": "What song is this?",
                    "responses": [
                        "This is '{song_name}' by {artist}, from the album '{album}'.",
                        "Currently playing: '{song_name}' by {artist}.",
                        "You're listening to '{song_name}', released in {year}.",
                    ],
                },
                {
                    "instruction": "Skip this song",
                    "responses": [
                        "Skipping to next track: '{song_name}' by {artist}.",
                        "Song skipped. Now playing '{song_name}'.",
                        "Next: '{song_name}' by {artist}.",
                    ],
                },
                {
                    "instruction": "Turn up the volume to {level}",
                    "responses": [
                        "Volume set to {level}%.",
                        "Increasing volume to level {level}.",
                        "Volume adjusted to {level}%. Current track: '{song_name}'.",
                    ],
                },
                {
                    "instruction": "Play {radio_station}",
                    "responses": [
                        "Tuning to {radio_station} at {frequency} FM.",
                        "Now playing {radio_station}.",
                        "{radio_station} is now on at {frequency}.",
                    ],
                },
                {
                    "instruction": "Connect my phone via Bluetooth",
                    "responses": [
                        "Searching for Bluetooth devices. Found '{device_name}'. Connecting...",
                        "Bluetooth pairing initiated with '{device_name}'.",
                        "Connected to '{device_name}' via Bluetooth. Audio ready.",
                    ],
                },
                {
                    "instruction": "Play {podcast_name} podcast",
                    "responses": [
                        "Playing '{podcast_name}' podcast. Episode: '{episode}' ({duration} min).",
                        "Starting '{podcast_name}', latest episode: '{episode}'.",
                        "Now playing '{podcast_name}'. You're {progress} minutes into this episode.",
                    ],
                },
                {
                    "instruction": "Shuffle my music",
                    "responses": [
                        "Shuffle mode enabled. Playing {count} songs from your library.",
                        "Shuffling your music collection. First track: '{song_name}'.",
                        "Shuffle activated. Now playing random tracks.",
                    ],
                },
                {
                    "instruction": "Play something relaxing",
                    "responses": [
                        "Playing 'Relaxing Drive' playlist. Ambient and chill tracks.",
                        "I've started a calm music playlist for you.",
                        "Now playing relaxing music. Genre: {genre}.",
                    ],
                },
                {
                    "instruction": "What's playing on {radio_station}?",
                    "responses": [
                        "{radio_station} is currently playing '{song_name}' by {artist}.",
                        "On {radio_station}: '{song_name}'.",
                        "{radio_station} - Now: '{song_name}', Next: '{next_song}'.",
                    ],
                },
                {
                    "instruction": "Pause the music",
                    "responses": [
                        "Music paused. '{song_name}' by {artist}.",
                        "Playback paused.",
                        "Audio paused at {timestamp}.",
                    ],
                },
                {
                    "instruction": "Play the next episode",
                    "responses": [
                        "Playing next episode: '{episode}' ({duration} min).",
                        "Starting next: '{episode}' from '{podcast_name}'.",
                        "Next episode loaded: '{episode}'.",
                    ],
                },
                {
                    "instruction": "Search for {artist_name}",
                    "responses": [
                        "Found {count} songs by {artist_name}. Playing top hits.",
                        "Searching for {artist_name}... Found albums: '{album1}', '{album2}'.",
                        "{artist_name} - {count} results. Now playing '{song_name}'.",
                    ],
                },
                {
                    "instruction": "Add this song to favorites",
                    "responses": [
                        "'{song_name}' added to your favorites.",
                        "Saved '{song_name}' by {artist} to favorites.",
                        "Added to favorites. You now have {count} favorite songs.",
                    ],
                },
            ]

        elif domain == SyntheticDomain.VEHICLE_STATUS:
            return [
                {
                    "instruction": "What's my tire pressure?",
                    "responses": [
                        "All tires are within normal range: FL: {fl} bar, FR: {fr} bar, RL: {rl} bar, RR: {rr} bar.",
                        "Tire pressure: Front Left {fl} bar, Front Right {fr} bar, Rear Left {rl} bar, Rear Right {rr} bar.",
                        "Tire pressure is optimal. All tires: {avg} bar average.",
                    ],
                },
                {
                    "instruction": "How much fuel do I have?",
                    "responses": [
                        "You have {liters} liters remaining, estimated range: {range} km.",
                        "Fuel level: {liters} liters. That's {range} km based on your driving style.",
                        "Current fuel: {liters}L, approximately {percent}% full. Range: {range} km.",
                    ],
                },
                {
                    "instruction": "What's the battery level?",
                    "responses": [
                        "Battery charge: {percent}% ({range} km range).",
                        "Your battery is at {percent}%. Estimated range: {range} km.",
                        "EV battery: {percent}% charged. You can drive approximately {range} km.",
                    ],
                },
                {
                    "instruction": "When is my next service?",
                    "responses": [
                        "Next service due in {distance} km or {days} days.",
                        "Service interval: {distance} km remaining. Last service: {last_date}.",
                        "Your next maintenance is scheduled in {distance} km.",
                    ],
                },
                {
                    "instruction": "Check engine oil level",
                    "responses": [
                        "Engine oil level is normal at {percent}%.",
                        "Oil level: {percent}%. Next oil change in {distance} km.",
                        "Engine oil is at optimal level ({percent}%).",
                    ],
                },
                {
                    "instruction": "What's the current mileage?",
                    "responses": [
                        "Total mileage: {mileage} km.",
                        "Odometer reading: {mileage} km.",
                        "Your vehicle has {mileage} km on the odometer.",
                    ],
                },
                {
                    "instruction": "Is my trunk open?",
                    "responses": [
                        "All doors and trunk are closed and locked.",
                        "Trunk is closed. All compartments secured.",
                        "Trunk status: closed. Vehicle is locked.",
                    ],
                },
                {
                    "instruction": "Lock all doors",
                    "responses": [
                        "All doors locked. Vehicle secured.",
                        "Doors and trunk locked.",
                        "Vehicle locked. Security system armed.",
                    ],
                },
                {
                    "instruction": "Turn on the headlights",
                    "responses": [
                        "Headlights activated in {mode} mode.",
                        "Headlights on. Brightness: {level}%.",
                        "Lights enabled. Front and rear illumination active.",
                    ],
                },
                {
                    "instruction": "What's the outside temperature?",
                    "responses": [
                        "Outside temperature: {temp}°C.",
                        "External temperature is {temp}°C. Cabin: {cabin_temp}°C.",
                        "It's {temp}°C outside right now.",
                    ],
                },
                {
                    "instruction": "Check windshield washer fluid",
                    "responses": [
                        "Washer fluid level: {percent}%. Sufficient for approximately {distance} km.",
                        "Windshield washer fluid is at {percent}%.",
                        "Washer fluid level is good ({percent}%).",
                    ],
                },
                {
                    "instruction": "What's my average fuel consumption?",
                    "responses": [
                        "Average fuel consumption: {consumption} L/100km over the last {distance} km.",
                        "Your average is {consumption} L/100km. Current trip: {trip_consumption} L/100km.",
                        "Fuel efficiency: {consumption} L/100km (last {distance} km).",
                    ],
                },
                {
                    "instruction": "Enable sport mode",
                    "responses": [
                        "Sport mode activated. Throttle response and steering enhanced.",
                        "Switching to sport mode. Performance settings engaged.",
                        "Sport mode on. Transmission set to dynamic shift program.",
                    ],
                },
                {
                    "instruction": "How far can I drive?",
                    "responses": [
                        "Based on current fuel/charge, you can drive approximately {range} km.",
                        "Estimated range: {range} km with {fuel} remaining.",
                        "You have {range} km of range left.",
                    ],
                },
                {
                    "instruction": "Show vehicle diagnostics",
                    "responses": [
                        "All systems normal. No warnings or errors detected.",
                        "Vehicle diagnostics: All systems OK. Last check: {time}.",
                        "System status: Optimal. Tire pressure, fluids, and battery all normal.",
                    ],
                },
            ]

        else:
            return []

    def _fill_template(self, template: dict[str, Any], domain: SyntheticDomain) -> dict:
        """Fill template with random values.

        Args:
            template: Template dict with instruction and responses
            domain: Domain context

        Returns:
            Complete conversation dict
        """
        instruction = template["instruction"]
        response_templates = template["responses"]
        response_template = self.rng.choice(response_templates)

        # Fill placeholders in instruction
        filled_instruction = self._fill_placeholders(instruction, domain)

        # Fill placeholders in response
        filled_response = self._fill_placeholders(response_template, domain)

        return {
            "instruction": filled_instruction,
            "input": "",
            "output": filled_response,
            "domain": domain.value,
            "metadata": {"template": instruction},
        }

    def _fill_placeholders(self, text: str, domain: SyntheticDomain) -> str:
        """Fill placeholders in text with random values.

        Args:
            text: Text with {placeholder} markers
            domain: Domain context for appropriate values

        Returns:
            Text with placeholders filled
        """
        # Define value pools by placeholder type
        destinations = ["Munich Central Station", "Airport Terminal 2", "BMW Museum",
                       "Shopping Mall", "Office Park", "Home"]
        poi_types = ["gas station", "restaurant", "parking garage", "EV charging station",
                     "hotel", "pharmacy"]
        routes = ["A9 highway", "B2 road", "city center route", "scenic route", "highway"]
        road_names = ["A9", "B2", "Main Street", "Highway 101"]
        road_types = ["highways", "toll roads", "unpaved roads"]
        locations = ["Main Street", "City Center", "Industrial Area", "Residential District"]
        cities = ["Munich", "Berlin", "Hamburg", "Frankfurt"]
        landmarks = ["the train station", "city hall", "the cathedral"]
        song_names = ["Highway Star", "Drive", "Ride", "Journey", "On the Road Again"]
        artists = ["Deep Purple", "The Cars", "Journey", "Queen", "AC/DC"]
        albums = ["Greatest Hits", "Best Of", "Live Collection"]
        playlist_names = ["Driving", "Road Trip", "Workout", "Chill", "Focus"]
        radio_stations = ["FM 100.5", "Classic Rock Radio", "Jazz FM 88.8"]
        podcast_names = ["Tech Talk", "Daily News", "Car Reviews", "History Stories"]
        episodes = ["Episode 145", "Latest Headlines", "Tech Trends 2026"]
        device_names = ["iPhone", "Samsung Galaxy", "Pixel Phone"]

        # Replace placeholders
        replacements = {
            "destination": lambda: self.rng.choice(destinations),
            "poi_type": lambda: self.rng.choice(poi_types),
            "route": lambda: self.rng.choice(routes),
            "route2": lambda: self.rng.choice(routes),
            "road_name": lambda: self.rng.choice(road_names),
            "road_type": lambda: self.rng.choice(road_types),
            "location": lambda: self.rng.choice(locations),
            "city": lambda: self.rng.choice(cities),
            "landmark": lambda: self.rng.choice(landmarks),
            "waypoint": lambda: self.rng.choice(destinations),
            "name": lambda: self.rng.choice(["Shell Station", "McDonald's", "City Parking", "Hotel Plaza"]),
            "temp": lambda: str(self.rng.randint(18, 26)),
            "current_temp": lambda: str(self.rng.randint(15, 30)),
            "passenger_temp": lambda: str(self.rng.randint(18, 26)),
            "driver_temp": lambda: str(self.rng.randint(18, 26)),
            "outside_temp": lambda: str(self.rng.randint(-5, 35)),
            "cabin_temp": lambda: str(self.rng.randint(18, 26)),
            "level": lambda: str(self.rng.randint(1, 7)),
            "mode": lambda: self.rng.choice(["face", "feet", "windshield", "auto"]),
            "quality": lambda: self.rng.choice(["Good", "Excellent", "Moderate"]),
            "humidity": lambda: str(self.rng.randint(30, 70)),
            "percent": lambda: str(self.rng.randint(20, 95)),
            "song_name": lambda: self.rng.choice(song_names),
            "artist": lambda: self.rng.choice(artists),
            "artist_name": lambda: self.rng.choice(artists),
            "album": lambda: self.rng.choice(albums),
            "album1": lambda: self.rng.choice(albums),
            "album2": lambda: self.rng.choice(albums),
            "year": lambda: str(self.rng.randint(1970, 2026)),
            "playlist_name": lambda: self.rng.choice(playlist_names),
            "radio_station": lambda: self.rng.choice(radio_stations),
            "frequency": lambda: str(self.rng.randint(88, 108)) + "." + str(self.rng.randint(0, 9)),
            "podcast_name": lambda: self.rng.choice(podcast_names),
            "episode": lambda: self.rng.choice(episodes),
            "device_name": lambda: self.rng.choice(device_names),
            "next_song": lambda: self.rng.choice(song_names),
            "genre": lambda: self.rng.choice(["Jazz", "Classical", "Ambient", "Lofi"]),
            "eta": lambda: str(self.rng.randint(5, 60)),
            "eta2": lambda: str(self.rng.randint(5, 60)),
            "distance": lambda: str(round(self.rng.uniform(0.5, 50), 1)),
            "speed": lambda: str(self.rng.choice([30, 50, 70, 80, 100, 120, 130])),
            "count": lambda: str(self.rng.randint(2, 8)),
            "time": lambda: str(self.rng.randint(2, 10)),
            "delay": lambda: str(self.rng.randint(5, 30)),
            "extra": lambda: str(self.rng.randint(3, 15)),
            "traffic_level": lambda: self.rng.choice(["light", "moderate", "heavy"]),
            "duration": lambda: str(self.rng.randint(20, 90)),
            "progress": lambda: str(self.rng.randint(5, 45)),
            "timestamp": lambda: f"{self.rng.randint(0, 3)}:{self.rng.randint(10, 59):02d}",
            "fl": lambda: str(round(self.rng.uniform(2.1, 2.5), 1)),
            "fr": lambda: str(round(self.rng.uniform(2.1, 2.5), 1)),
            "rl": lambda: str(round(self.rng.uniform(2.3, 2.7), 1)),
            "rr": lambda: str(round(self.rng.uniform(2.3, 2.7), 1)),
            "avg": lambda: str(round(self.rng.uniform(2.2, 2.6), 1)),
            "liters": lambda: str(self.rng.randint(5, 60)),
            "range": lambda: str(self.rng.randint(50, 600)),
            "days": lambda: str(self.rng.randint(30, 180)),
            "last_date": lambda: f"{self.rng.randint(1, 12)}/{self.rng.randint(1, 28)}/2025",
            "mileage": lambda: str(self.rng.randint(10000, 150000)),
            "consumption": lambda: str(round(self.rng.uniform(5.5, 9.5), 1)),
            "trip_consumption": lambda: str(round(self.rng.uniform(5.0, 10.0), 1)),
            "fuel": lambda: str(self.rng.randint(10, 50)) + "L",
        }

        result = text
        for placeholder, generator in replacements.items():
            if "{" + placeholder + "}" in result:
                result = result.replace("{" + placeholder + "}", generator())

        return result
