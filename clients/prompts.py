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
