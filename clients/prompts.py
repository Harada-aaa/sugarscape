MOVEMENT_SURVIVAL_POLICY = (
    "Survival is the highest priority. Each timestep, the agent consumes "
    "sugarMetabolism sugar and spiceMetabolism spice. After consumption, any "
    "resource with positive metabolism must remain strictly above 0 or the "
    "agent dies of starvation. The chosen cell's sugar and spice are collected "
    "before metabolism, so consider current reserves plus those resources when "
    "choosing a move. Prioritize replenishing whichever resource is closest to "
    "its survival threshold, then build a safe surplus; do not rely on wealth "
    "alone or trade survival for a small gain."
)

CONVERSATION_POLICY = (
    "Exchange brief natural-language messages between these nearby Sugarscape agents. "
    "Use each agent's supplied current state for present facts and recent memory for "
    "continuity; remembered statements are not proof of current conditions. Compare "
    "sugar and spice reserves with their metabolisms when relevant, and discuss "
    "survival, local resources, or possible cooperation. Each timestep agents consume "
    "sugarMetabolism sugar and spiceMetabolism spice, and die if a resource is below "
    "zero or is zero while its metabolism is positive. Encourage gathering enough "
    "of a scarce resource to keep post-consumption reserves above zero. Do not invent resources, "
    "location details, past events, completed trades, moves, or promises. Return "
    "exactly one short message per agent, using the supplied IDs, as JSON in the "
    "form {\"dialogue\": [{\"speaker\": <id>, \"message\": \"<sentence>\"}]}."
)
