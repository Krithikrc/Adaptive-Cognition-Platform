# web_app/utils.py

from flask import session
import uuid

# Function to store an anonymous learning path in session
def _store_anonymous_path(path_id, path_data=None):
    """
    Store a learning path for anonymous users in session.
    """
    if 'anonymous_paths' not in session:
        session['anonymous_paths'] = {}
    
    # Handle both new (path_id, path_data) and old (path_data) signatures
    if path_data is None:
        actual_path_data = path_id
        actual_path_id = actual_path_data.get('id', str(uuid.uuid4()))
    else:
        actual_path_data = path_data
        actual_path_id = path_id
        
    session['anonymous_paths'][actual_path_id] = actual_path_data
    return actual_path_id

# Function to load an anonymous learning path from session
def _load_anonymous_path(path_id):
    """
    Retrieve a learning path for an anonymous user from session.
    """
    return session.get('anonymous_paths', {}).get(path_id)