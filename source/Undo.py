# Stores the blobs when user creates, modify or remove blobs in an array of changes (operations)
# Usage is: addBlob when you create a blob, removeBlob when you (guess) remove a blob
# BUT if you want to modify  blob make a copy, remove the original modify the copy and add the copy.
# similar approach when splitting or joining blobs.

class Undo(object):
    def __init__(self):
        self.position = -1
        self.max_undo = 200
        self.operations = []
        self.operation = self.emptyOperation()   #current operation

    @staticmethod
    def emptyOperation():
        # 'remove' and 'add' hold regions; 'matches' (table, rows removed, rows added); the others
        # (image, region or point, old value, new value)
        return { 'remove':[], 'add':[], 'class':[], 'pointclass':[], 'group':[], 'matches':[] }

    def addBlob(self, blob):
        self.operation['remove'].append(blob)

    def removeBlob(self, blob):
        self.operation['add'].append(blob)

    def setBlobClass(self, img, blob, old_class_name, new_class_name):
        self.operation['class'].append((img, blob, old_class_name, new_class_name))

    def setPointClass(self, img, point, old_class_name, new_class_name):
        self.operation['pointclass'].append((img, point, old_class_name, new_class_name))

    def setBlobGroup(self, img, blob, old_group, new_group):
        self.operation['group'].append((img, blob, old_group, new_group))

    def setMatches(self, table, removed, added):
        self.operation['matches'].append((table, removed, added))

    def renameClass(self, old_name, new_name):
        """
        Keep the history in step with a class that has been renamed in the dictionary.
        """
        def renamed(name):
            return new_name if name == old_name else name

        for operation in self.operations + [self.operation]:
            for key in ('class', 'pointclass'):
                operation[key][:] = [(img, ann, renamed(old), renamed(new)) for img, ann, old, new in operation[key]]
            for blob in operation['add'] + operation['remove']:
                blob.class_name = renamed(blob.class_name)
            for table, removed, added in operation['matches']:
                for rows in (removed, added):
                    rows['Class'] = rows['Class'].map(renamed)

    def saveUndo(self):
        """
        Will mark an undo step using the changes recorded since the previous one.
        """
        # an operation that changed nothing leaves the history, and what can be redone, as it was
        if not any(self.operation.values()):
            return

        #clip future redo, invalidated by a new change
        self.operations = self.operations[:self.position+1]

        self.operations.append(self.operation)
        self.operation = self.emptyOperation()
        if len(self.operations) > self.max_undo:
            self.operations.pop(0)
        self.position = len(self.operations) - 1

    def lastOperation(self):
        """
        The last operation made, or None.
        """
        return self.operations[self.position] if 0 <= self.position < len(self.operations) else None

    def undo(self):
        if len(self.operations) == 0:
            return None
        if self.position < 0:
            return None

        # operation = self.undo_operations.pop(-1)
        operation = self.operations[self.position]
        self.position -= 1
        return operation


    def redo(self):
        if self.position >= len(self.operations) - 1:
            return None
        self.position += 1
        operation = self.operations[self.position]
        return operation
