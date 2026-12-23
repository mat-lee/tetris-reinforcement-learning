from const import *
import numpy as np
from collections import deque
from operator import itemgetter
from piece_location import PieceLocation

# Each slice checks one mino for every possible policy position at once.
def _mino_slices(piece_type, rotation):
    left = piece_rotation_col_buffer[piece_type][rotation]
    top = piece_rotation_row_buffer[piece_type][rotation]
    return tuple((slice(y - top, y - top + ROWS), slice(x - left, x - left + COLS))
                 for x, y in mino_coords_dict[piece_type][rotation])

MINO_SLICES = {
    piece_type: [_mino_slices(piece_type, rotation) for rotation in rotations]
    for piece_type, rotations in policy_pieces.items()
}

def _rotation_kicks(piece_type, rotation):
    """Map a piece origin to destination graph cells in first-fit kick order."""
    table = i_wallkicks if piece_type == "I" else wallkicks
    rotations = []
    for direction in (1, 2, 3):
        target = (rotation + direction) % 4
        top = piece_rotation_row_buffer[piece_type][target]
        left = piece_rotation_col_buffer[piece_type][target]
        kicks = table[rotation][target]
        offsets = tuple((left + dx, top - dy,
                         piece_type == "T" and direction != 2 and i == len(kicks) - 1)
                        for i, (dx, dy) in enumerate(kicks))
        rotations.append((target, offsets))
    return tuple(rotations)

ROTATION_KICKS = {
    piece_type: [_rotation_kicks(piece_type, rotation) for rotation in range(4)]
    for piece_type in policy_pieces
}

GRAPH_H = ROWS
GRAPH_W = COLS


class MoveGenerator:
    """Handles piece movement generation with multiple algorithms."""
    
    def __init__(self, player, policy_shape, policy_pieces, policy_piece_to_index, 
                 piece_dict, mino_coords_dict, rows, spawn_row):
        self.player = player
        self.POLICY_SHAPE = policy_shape
        self.policy_pieces = policy_pieces
        self.policy_piece_to_index = policy_piece_to_index
        self.piece_dict = piece_dict
        self.mino_coords_dict = mino_coords_dict
        self.ROWS = rows
        self.SPAWN_ROW = spawn_row
        
        # State for current generation
        self.sim_player = None
        self.piece = None
        self.next_location_queue = None
        self.place_location_queue = None
        self.checked_list = None
        # Per-rotation true coords -> policy coords buffers for the current piece
        self.row_buffer = None
        self.col_buffer = None
        
    def generate_moves(self, algorithm='brute-force'):
        """Main entry point for move generation."""
        new_policy = np.zeros(self.POLICY_SHAPE)

        grid = self.player.board.grid
        occupied = (np.asarray(grid) != 0).any(axis=1)
        first = int(occupied.argmax())
        self.highest_row = first if occupied[first] else len(grid)

        if algorithm == 'convolutional':
            # Three blocked cells cover the maximum offset of an I mino.
            self.empty = np.zeros((ROWS + 3, COLS + 3), dtype=bool)
            # Boards mix integer garbage and string piece names.
            self.empty[:ROWS, :COLS] = [[cell == 0 for cell in row] for row in grid]

        # Try both current piece and held piece
        piece_types = self._get_piece_types_to_check()
        
        for piece_type in piece_types:
            if piece_type is not None:
                piece_moves = self._generate_moves_for_piece(piece_type, algorithm)
                new_policy = np.logical_or(new_policy, piece_moves)
        
        return new_policy
    
    def _get_piece_types_to_check(self):
        """Get the piece types to check (current and held)."""
        sim_player = self.player.copy()
        piece_1 = sim_player.piece.type if sim_player.piece else None
        
        sim_player.hold_piece()
        piece_2 = sim_player.piece.type if sim_player.piece else None
        
        # Only return unique piece types
        if piece_1 == piece_2:
            return [piece_1] if piece_1 is not None else []
        return [p for p in [piece_1, piece_2] if p is not None]
    
    def _generate_moves_for_piece(self, piece_type, algorithm):
        """Generate all possible moves for a specific piece type."""
        policy_matrix = np.zeros(self.POLICY_SHAPE)
        
        # Set up simulation state
        self.sim_player = self.player.copy()
        if self.sim_player.piece is None or self.sim_player.piece.type != piece_type:
            self.sim_player.hold_piece()
        
        self.piece = self.sim_player.piece
        if self.piece is None:
            return policy_matrix

        self.row_buffer = piece_rotation_row_buffer[self.piece.type]
        self.col_buffer = piece_rotation_col_buffer[self.piece.type]

        # Initialize tracking structures
        self._initialize_tracking_structures()
        
        # Set starting position
        self._set_starting_position()
        
        # Generate moves using specified algorithm
        algorithm_map = {
            'brute-force': self._brute_force_algorithm,
            'faster-but-loss': self._optimized_algorithm,
            'harddrop': self._harddrop_algorithm,
            'convolutional': self._convolutional_algorithm,
            # 'conv-optimized': self._conv_optimized_algorithm
        }
        
        if algorithm not in algorithm_map:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        # Determine if piece can rotate
        check_rotations = self.piece.type != "O"
        
        algorithm_map[algorithm](check_rotations)
        
        # Convert placements to policy matrix
        return self._convert_placements_to_policy()
    
    def _initialize_tracking_structures(self):
        """Initialize queues and tracking arrays."""
        self.next_location_queue = deque()
        self.place_location_queue = []
        
        # The action space in policy format: [rotation, row, col, t_spin_state],
        # where (row, col) are policy coords
        t_spin_states = 3 if self.piece.type == "T" else 1
        self.checked_list = np.zeros((4, ROWS, COLS, t_spin_states), dtype=int)
    
    def _set_starting_position(self):
        """Set the piece to its starting position."""
        highest_row = self.highest_row
        starting_row = max(highest_row - len(self.piece_dict[self.piece.type]), 
                          self.ROWS - self.SPAWN_ROW)
        self.piece.location.y = starting_row
        
        self._check_add_to_sets(self.piece.type, self.piece.location.copy(), check_placement=True)
    
    def _check_add_to_sets(self, piece_type, piece_location, check_placement=False):
        """Add a location to be checked if not already processed."""
        if not self._already_checked(piece_type, piece_location):
            # Special handling for T-piece rotation states
            should_skip = False
            if piece_type == "T" and piece_location.rotation_just_occurred:
                non_rotated_location = piece_location.copy()
                non_rotated_location.rotation_just_occurred = False
                if self._already_checked(piece_type, non_rotated_location):
                    should_skip = True
            
            if not should_skip:
                self.next_location_queue.append(piece_location)
                self._mark_checked(piece_type, piece_location)
            
            # Check if it can be placed
            if check_placement:
                coords = [[col + piece_location.x, row + piece_location.y + 1] 
                         for col, row in self.mino_coords_dict[self.piece.type][piece_location.rotation]]
                if self.sim_player.collision(coords):
                    self.place_location_queue.append(piece_location)
    
    def _checked_index(self, piece_location):
        """Convert a location to its policy-coord index in checked_list."""
        rotation = piece_location.rotation
        index = 0
        if piece_location.rotation_just_occurred:
            index = 1
        if piece_location.rotation_just_occurred_and_used_last_tspin_kick:
            index = 2
        return (rotation,
                piece_location.y + self.row_buffer[rotation],
                piece_location.x + self.col_buffer[rotation],
                index)

    def _already_checked(self, piece_type, piece_location):
        """Check if a location has already been processed."""
        return self.checked_list[self._checked_index(piece_location)] == 1

    def _mark_checked(self, piece_type, piece_location):
        """Mark a location as processed."""
        self.checked_list[self._checked_index(piece_location)] = 1
    
    def _brute_force_algorithm(self, check_rotations):
        """Exhaustive search algorithm that finds all possible moves."""
        while len(self.next_location_queue) > 0:
            piece_location = self.next_location_queue.popleft()
            piece_location_copy = piece_location.copy()
            
            self.piece.location = piece_location_copy.copy()
            self.piece.coordinates = self.piece.get_self_coords
            
            # Check left, right, and down moves
            for move in [[1, 0], [-1, 0], [0, 1]]:
                if self.sim_player.can_move(self.piece, x_offset=move[0], y_offset=move[1]):
                    new_location = self.piece.location.copy()
                    new_location.x += move[0]
                    new_location.y += move[1]
                    new_location.rotation_just_occurred = False
                    new_location.rotation_just_occurred_and_used_last_tspin_kick = False
                    
                    self._check_add_to_sets(self.piece.type, new_location, check_placement=True)
            
            # Check rotations
            if check_rotations:
                for i in range(1, 4):
                    self.sim_player.try_wallkick(i)
                    
                    new_location = self.piece.location.copy()
                    if new_location.y >= 0:  # Avoid negative indexing
                        self._check_add_to_sets(self.piece.type, new_location, check_placement=True)
                    
                    # Reset piece locations
                    if i != 3:  # Don't need to reset on last rotation
                        self.piece.location = piece_location_copy.copy()
    
    def _optimized_algorithm(self, check_rotations):
        """Faster algorithm with phase-based approach."""
        # Phase 1: Get initial rotations
        phase_2_queue = deque()
        piece_location = self.next_location_queue.popleft()
        piece_location_copy = piece_location.copy()
        
        self.piece.location = piece_location_copy.copy()
        self.piece.coordinates = self.piece.get_self_coords
        phase_2_queue.append(piece_location.copy())
        
        if check_rotations:
            for i in range(1, 4):
                self.sim_player.try_wallkick(i)
                phase_2_queue.append(self.piece.location.copy())
                self._mark_checked(self.piece.type, self.piece.location)
                
                if i != 3:
                    self.piece.location = piece_location_copy.copy()
        
        # Phase 2: Horizontal movement for each rotation
        phase_3_queue = deque()
        while len(phase_2_queue) > 0:
            piece_location = phase_2_queue.popleft()
            phase_3_queue.append(piece_location.copy())
            
            for x_dir in [-1, 1]:
                self.piece.location = piece_location.copy()
                self.piece.coordinates = self.piece.get_self_coords
                self.piece.location.rotation_just_occurred = False
                self.piece.location.rotation_just_occurred_and_used_last_tspin_kick = False
                
                while self.sim_player.can_move(self.piece, x_offset=x_dir):
                    self.piece.location.x += x_dir
                    self.piece.coordinates = self.piece.get_self_coords
                    self._mark_checked(self.piece.type, self.piece.location)
                    phase_3_queue.append(self.piece.location.copy())
        
        # Phase 3: Vertical movement (drop to bottom)
        while len(phase_3_queue) > 0:
            piece_location = phase_3_queue.popleft()
            piece_location_copy = piece_location.copy()
            self.piece.location = piece_location_copy.copy()
            self.piece.coordinates = self.piece.get_self_coords
            
            while self.sim_player.can_move(self.piece, y_offset=1):
                self.piece.location.y += 1
                self.piece.coordinates = self.piece.get_self_coords
                self._mark_checked(self.piece.type, self.piece.location)
            
            # Check these using the normal algorithm and add as placement
            self.next_location_queue.append(self.piece.location.copy())
            self.place_location_queue.append(self.piece.location.copy())
        
        # Phase 4: Use brute force on remaining positions
        self._brute_force_algorithm(check_rotations)
    
    def _harddrop_algorithm(self, check_rotations):
        """Simple algorithm that only considers hard drops."""
        # Phase 1: Get all rotations
        phase_2_queue = deque()
        piece_location = self.next_location_queue.popleft()
        piece_location_copy = piece_location.copy()
        
        self.piece.location = piece_location_copy.copy()
        self.piece.coordinates = self.piece.get_self_coords
        phase_2_queue.append((self.piece.location.x, self.piece.location.y, self.piece.location.rotation))
        
        if check_rotations:
            for i in range(1, 4):
                self.sim_player.try_wallkick(i)
                phase_2_queue.append((self.piece.location.x, self.piece.location.y, self.piece.location.rotation))
                
                if i != 3:
                    self.piece.location = piece_location_copy.copy()
        
        # Phase 2: Horizontal movement
        phase_3_queue = deque()
        while len(phase_2_queue) > 0:
            x, y, rotation = phase_2_queue.popleft()
            phase_3_queue.append((x, y, rotation))
            
            for x_dir in [-1, 1]:
                self.piece.location.x, self.piece.location.y, self.piece.location.rotation = x, y, rotation
                self.piece.coordinates = self.piece.get_self_coords
                
                while self.sim_player.can_move(self.piece, x_offset=x_dir):
                    new_x = self.piece.location.x + x_dir
                    self.piece.location.x = new_x
                    self.piece.coordinates = self.piece.get_self_coords
                    phase_3_queue.append((new_x, y, rotation))
        
        # Phase 3: Hard drop to bottom
        while len(phase_3_queue) > 0:
            x, y, rotation = phase_3_queue.popleft()
            self.piece.location.x, self.piece.location.y, self.piece.location.rotation = x, y, rotation
            self.piece.coordinates = self.piece.get_self_coords
            
            while self.sim_player.can_move(self.piece, y_offset=1):
                self.piece.location.y += 1
                self.piece.coordinates = self.piece.get_self_coords
            
            # Create location object for placement
            final_location = self.piece.location.copy()
            final_location.rotation_just_occurred = False
            final_location.rotation_just_occurred_and_used_last_tspin_kick = False
            
            self.place_location_queue.append(final_location)
    
    def _convolutional_algorithm(self, check_rotations):
        """
        Advanced convolutional algorithm that finds all moves including spins.
        
        Process:
        1. Intersect empty cells for each piece rotation to create movement graphs
        2. Start BFS traversal from spawn position within each graph
        3. When hitting graph boundaries, attempt rotations (wallkicks)
        4. If rotation succeeds, jump to corresponding position in new rotation's graph
        5. Continue traversal until all reachable positions found
        """
        def find_reachable_positions(movement_graph, start_row, start_col, skip_start_placement):
            """BFS to find all positions reachable via left/right/down movement.

            Operates entirely in policy coords (graph indices)."""
            # The caller validated the start cell. Mark each cell on enqueue
            # and visit the growing list in FIFO order, reusing its tuples.
            boundary_positions = []
            placeable_positions = []
            start = (start_row, start_col)
            queue = [start]
            movement_graph[start_row][start_col] = 2

            for position in queue:
                row, col = position
                graph_row = movement_graph[row]

                # Down
                below = row + 1
                is_boundary = below == GRAPH_H or movement_graph[below][col] == 0
                if is_boundary:
                    placeable_positions.append(position)
                elif movement_graph[below][col] == 1:
                    movement_graph[below][col] = 2
                    queue.append((below, col))

                # Right
                right = col + 1
                if right >= GRAPH_W:
                    is_boundary = True
                else:
                    value = graph_row[right]
                    if value == 1:
                        graph_row[right] = 2
                        queue.append((row, right))
                    elif value == 0:
                        is_boundary = True

                # Left
                left = col - 1
                if left < 0:
                    is_boundary = True
                else:
                    value = graph_row[left]
                    if value == 1:
                        graph_row[left] = 2
                        queue.append((row, left))
                    elif value == 0:
                        is_boundary = True

                if is_boundary:
                    boundary_positions.append(position)

            # A grounded spin can also be a non-spin only if the piece
            # can slide away and back. Keep the arrival flags in tight pockets.
            if skip_start_placement and len(queue) == 1:
                placeable_positions.clear()

            return boundary_positions, placeable_positions

        # Main algorithm starts here
        
        # All four minos must land on empty cells. Symmetric rotations
        # share the same geometry but need independent BFS visit markers.
        graphs = []
        for a, b, c, d in MINO_SLICES[self.piece.type]:
            empty = self.empty
            graphs.append((empty[a] & empty[b] & empty[c] & empty[d]).astype(np.uint8))
        movement_graphs = [graphs[r % len(graphs)].tolist() for r in range(4)]

        # Step 2: Simple position tracking for rotations
        rotation_queue = deque()

        # Tracks (x, y, rotation, rotation_just_occurred, used_last_kick) tuples
        # already enqueued, so a rotation state reached via multiple boundary
        # cells (or the same as spawn) isn't reprocessed and re-sorted for free.
        seen_rotation_states = set()

        def enqueue_rotation_state(state):
            if state not in seen_rotation_states:
                seen_rotation_states.add(state)
                rotation_queue.append(state)

        piece_type = self.piece.type
        is_t = piece_type == "T"
        rotation_kicks = ROTATION_KICKS[piece_type]

        def enqueue_rotations(x, y, rotation):
            for target, offsets in rotation_kicks[rotation]:
                graph = movement_graphs[target]
                for dx, dy, used_last in offsets:
                    row, col = y + dy, x + dx
                    if row < 0:
                        # A valid kick above the graph still stops the kick search.
                        new_x = col - self.col_buffer[target]
                        new_y = row - self.row_buffer[target]
                        if self.sim_player.collision(
                            [[new_x + mx, new_y + my]
                             for mx, my in self.mino_coords_dict[piece_type][target]]):
                            continue
                        break
                    if row >= GRAPH_H or not 0 <= col < GRAPH_W:
                        continue
                    cell = graph[row][col]
                    if not cell:
                        continue

                    # A visited cell needs no more traversal. A grounded T can
                    # still add a spin placement, including a last-kick spin.
                    if cell == 2 and (not is_t or (row + 1 < GRAPH_H and graph[row + 1][col])):
                        break
                    new_y = row - self.row_buffer[target]
                    if new_y >= 0:
                        enqueue_rotation_state((col - self.col_buffer[target], new_y,
                                                target, is_t, used_last))
                    break  # First fit wins even if already visited.

        # Step 3: Start traversal from spawn position
        spawn_x = self.piece.location.x
        spawn_y = self.piece.location.y
        spawn_rotation = self.piece.location.rotation

        # Add spawn position to queue
        enqueue_rotation_state((spawn_x, spawn_y, spawn_rotation, False, False))

        # Perform rotations initially
        enqueue_rotations(spawn_x, spawn_y, spawn_rotation)

        while rotation_queue:
            current_x, current_y, current_rotation, rotation_occurred, used_last_kick = rotation_queue.popleft()

            graph = movement_graphs[current_rotation]
            row_buffer = self.row_buffer[current_rotation]
            col_buffer = self.col_buffer[current_rotation]
            current_row = current_y + row_buffer
            current_col = current_x + col_buffer

            position_is_not_valid = (
                current_row < 0 or current_row >= GRAPH_H or # Out of vertical bounds
                current_col < 0 or current_col >= GRAPH_W or # Out of horizontal bounds
                graph[current_row][current_col] == 0 # Not valid position (0 = blocked)
            )

            # Piece checking order of operations:
            if position_is_not_valid: # Out of bounds
                continue

            is_placeable = (
                current_row + 1 >= GRAPH_H or  # At bottom of grid
                graph[current_row + 1][current_col] == 0  # Blocked below
            )

            already_placed = False

            if is_placeable:
                # Every placeable position is added to the placement queue.
                # Stored as a plain tuple (not PieceLocation) to avoid dataclass
                # allocation overhead in this hot loop; _convert_placements_to_policy
                # unpacks convolutional-path entries by index.
                self.place_location_queue.append((current_x, current_y, current_rotation, rotation_occurred, used_last_kick))
                already_placed = True

            position_already_processed = graph[current_row][current_col] == 2

            if position_already_processed: # Already processed non-placeable position
                continue

            # Step 4: Find all reachable positions in current rotation's graph
            boundary, placeable = find_reachable_positions(
                graph, current_row, current_col, already_placed
            )

            # Add all reachable positions as valid placements (only if boundary below)
            for row, col in placeable:
                self.place_location_queue.append((col - col_buffer, row - row_buffer, current_rotation, False, False))

            # Step 5: Attempt rotations from boundary positions
            if check_rotations:
                for boundary_row, boundary_col in boundary:
                    enqueue_rotations(boundary_col - col_buffer, boundary_row - row_buffer,
                                      current_rotation)

            # Visit smaller y first. A lower entry can mark cells visited
            # before a higher entry reaches them, losing non-spin placements.
            rotation_queue = deque(sorted(rotation_queue, key=itemgetter(1)))

    
    def _convert_placements_to_policy(self):
        """Convert the placement queue to policy matrix format.

        Placements are either PieceLocation objects (brute-force/harddrop/
        faster-but-loss paths, and the initial spawn-position check shared by
        all algorithms) or plain 5-tuples
        (x, y, rotation, rotation_just_occurred, used_last_kick) (appended by
        the convolutional path's hot loop, to avoid per-placement PieceLocation
        allocation there). The queue can therefore be mixed-type.
        """
        policy_matrix = np.zeros(self.POLICY_SHAPE, dtype=bool)

        piece_type = self.piece.type
        is_T = piece_type == "T"
        n_rotations = len(self.policy_pieces[piece_type])
        piece_policy_idx = self.policy_piece_to_index[piece_type]
        row_buffer = self.row_buffer
        col_buffer = self.col_buffer

        pi_list = []
        ri_list = []
        ci_list = []

        for loc in self.place_location_queue:
            if type(loc) is tuple:
                x, y, o, rotation_just_occurred, used_last_kick = loc
            else:
                x, y, o = loc.x, loc.y, loc.rotation
                rotation_just_occurred = loc.rotation_just_occurred
                used_last_kick = loc.rotation_just_occurred_and_used_last_tspin_kick

            # Determine T-spin index
            t_spin_index = 0
            if is_T:
                if used_last_kick:
                    t_spin_index = 2
                elif rotation_just_occurred:
                    t_spin_index = 1

            # Get policy index; redundant rotations (Z/S/I 2 and 3, O all) share one
            rotation_index = o % n_rotations
            pi_list.append(piece_policy_idx[rotation_index][t_spin_index])

            # Policy coords = topmost, leftmost mino of the placement, so redundant
            # rotations of the same placement encode to the same cell
            ri_list.append(y + row_buffer[o])
            ci_list.append(x + col_buffer[o])

        if pi_list:
            policy_matrix[pi_list, ri_list, ci_list] = True

        return policy_matrix


def get_move_matrix(player, algo='brute-force'):
    """
    Main function to generate move matrix for a player.
    
    Args:
        player: The player object containing game state
        algo: Algorithm to use:
            - 'brute-force': Slow but finds every move (100% accuracy)
            - 'faster-but-loss': Faster, 98% accuracy
            - 'harddrop': No spins, just harddrops (fastest)
            - 'convolutional': Advanced algorithm using convolution for complete move finding
            - 'conv-optimized': Optimized convolutional algorithm for better performance
    
    Returns:
        numpy array representing valid moves
        
    Notes:
        - With the true coordinate system, pieces can be placed with negative x values
        - The policy encodes each placement at the (row, col) of its topmost,
          leftmost mino: true coords + coords_to_policy_row/col_buffer[policy_index]
        - Every placement therefore lands within indices [0, ROWS) x [0, COLS)
    """
    # These constants should be imported or passed as parameters in real usage
    # For now, assuming they're globally available or part of player object
    generator = MoveGenerator(
        player=player,
        policy_shape=POLICY_SHAPE,
        policy_pieces=policy_pieces,
        policy_piece_to_index=policy_piece_to_index,
        piece_dict=piece_dict,
        mino_coords_dict=mino_coords_dict,
        rows=ROWS,
        spawn_row=SPAWN_ROW
    )
    
    return generator.generate_moves(algo)